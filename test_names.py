# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path

import hub_dataset
import name_check
import name_edit
import name_reader
import name_report
import names
import roster
import roster_brief
from rerank import fingerprint, read
from research.names import verify


class Examples(unittest.TestCase):
    def test_sets(self):
        groups = names.groups()
        practice = names.practice()
        hint = names.examples(hint=True)
        self.assertEqual(len(practice), 96)
        self.assertEqual(len(groups), 24)
        self.assertEqual(len(hint), 6)
        pins = read(names.HERE / "inputs.json")
        self.assertEqual(
            fingerprint(pins),
            "b41eb09e7cbdfe69d0818bc07baadb29c5cfc05797256488dc3739749e7f5228",
        )
        self.assertEqual(
            pins["sets"],
            {
                k: fingerprint(v)
                for k, v in (("groups", groups), ("hint", hint), ("practice", practice))
            },
        )
        prompts = [p for p, key in practice]
        for rows in [*groups.values(), *hint.values()]:
            self.assertEqual(len(rows), 24)
            prompts.extend(p for p, key in rows)
        self.assertEqual(len(set(prompts)), 816)
        for k, rows in hint.items():
            self.assertEqual(
                Counter(x[1] for x in rows), {label: 8 for label in names.LABELS}
            )
            self.assertEqual(
                [(p.replace(names.HINT, ""), key) for p, key in rows], groups[k]
            )
        for h in ("small", "4b"):
            prior = read(roster_brief.HERE / "inputs.json")[h]
            for k, ids in prior.items():
                if not k.startswith("direct"):
                    self.assertEqual(ids, pins[h][k])


@unittest.skipUnless(find_spec("torch"), "optional PyTorch")
class OutputEdit(unittest.TestCase):
    def test_fit(self):
        import torch

        x = torch.eye(3)
        delta = name_edit.fit(
            x, torch.tensor([0.0, -8.0, 1.0]), torch.tensor([True, False, False])
        )
        torch.testing.assert_close(delta, torch.tensor([4.0, 0.0, -5.0]) / 1.01)

    def test_scope_and_cleanup(self):
        import torch

        model = torch.nn.Linear(2, 3, bias=False)
        x = torch.tensor([[[2.0, 2.0], [1.0, 3.0]], [[7.0, 8.0], [2.0, 4.0]]])
        original = model(x)
        before = model.weight.detach().clone()
        with name_edit.install(model, 1, [1.0, 2.0]):
            changed = model(x)
            first = original.clone()
            first[:, -1, 1] += torch.tensor([7.0, 10.0])
            torch.testing.assert_close(changed, first)
            self.assertTrue(torch.equal(model(x), original))
        self.assertTrue(torch.equal(model(x), original))
        with self.assertRaises(ValueError), name_edit.install(model, 1, [1.0, 2.0]):
            raise ValueError("generation failed")
        self.assertTrue(torch.equal(model(x), original))
        self.assertTrue(torch.equal(before, model.weight))
        self.assertFalse(model._forward_hooks)


class Comparison(unittest.TestCase):
    def test_exact_identity(self):
        for i in range(24):
            for j, label in enumerate(names.LABELS):
                case = name_reader.structured(i, j)
                self.assertEqual(set(roster.exact(case).values()), {label})
                x, y = case["aliases"][0]
                case["aliases"] = [[y.swapcase(), x.swapcase()]]
                self.assertEqual(set(roster.exact(case).values()), {label})
                case["aliases"].append([x, "Other"])
                with self.assertRaises(ValueError):
                    roster.exact(case)
        row = name_reader.structured(0, 0)
        row["entries"].append(row["right"])
        with self.assertRaises(ValueError):
            roster.exact(row)
        for aliases in (0, ["a"], [["n", "N"]], [["", "m"]]):
            with self.assertRaises(ValueError):
                roster.exact({**row, "aliases": aliases})

    def test_bad_vector(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "edit.json"
            info = {
                "format": name_edit.FORMAT,
                "model": "A",
                "token": 1,
                "fit": {},
                "practice": fingerprint(names.practice()),
                "vector": [1.0, 0.0],
            }
            p.write_text(json.dumps(info))
            self.assertEqual(name_edit.load(p, "A", 1, 2), info)
            for change in (
                {"model": "B"},
                {"token": True},
                {"token": 2},
                {"practice": "bad"},
                {"vector": [0.0, 0.0]},
                {"vector": [True, False]},
                {"vector": [0.5]},
                {"vector": [float("inf"), 1]},
            ):
                p.write_text(json.dumps({**info, **change}))
                with self.assertRaises(ValueError):
                    name_edit.load(p, "A", 1, 2)

    def test_private_and_restore(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "my.json"
            item = {"prompt": "</pre><script>1</script>", "expected": "5"}
            for invalid in [[], [{}], [item, item], [{**item, "prompt": " "}]]:
                p.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    name_check.custom(p, 1)
            p.write_text(json.dumps([item]))
            groups = name_check.custom(p, 1)

        def output(text):
            return {"private-1": [{"text": text, "limited": False}]}

        runs = {
            "original": output("5"),
            "edited": output("<img>"),
            "removed": output("4"),
            "reloaded": output("<img>"),
        }
        page, diffs = name_check.private_page(groups, runs)
        self.assertNotIn("<script>", page)
        self.assertNotIn("<img>", page)
        self.assertIn("Lost 1", page)
        self.assertEqual(diffs, {"removed": ["private-1-1"]})

    def test_saved(self):
        data = list(name_check.examples())
        self.assertEqual(len(data), 288)
        self.assertEqual(len({x["id"] for x in data}), 288)
        self.assertEqual(len({x["case_id"] for x in data}), 24)
        self.assertEqual(
            hub_dataset.render("names"),
            (hub_dataset.DESTINATION / "names.jsonl").read_bytes(),
        )
        items = [
            {"id": x["id"], "reply": x["expected"], "limited": False} for x in data
        ]
        items[0]["limited"] = True
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "replies.jsonl"
            out = Path(d) / "out"

            def write(rows):
                f.write_text("".join(json.dumps(x) + "\n" for x in reversed(rows)))

            write(items)
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    name_check.main(["--replies", str(f), "--out", str(out)]), 0
                )
            s = read(out / "scores.json")["fresh"]
            self.assertEqual(len(s["hint"]["complete"]), 24)
            self.assertEqual(len(s["original"]["complete"]), 23)
            self.assertEqual(s["original"]["invalid"], ["name-1-1"])
            self.assertEqual(s["hint"]["gains"], ["name-1-1"])
            for bad in (
                items[:-1],
                items + [items[0]],
                [{**items[0], "limited": 1}, *items[1:]],
            ):
                write(bad)
                with self.assertRaises(ValueError):
                    name_check.main(["--replies", str(f), "--out", str(out)])

    def test_report_and_rejection(self):
        report = name_report.report()
        with redirect_stdout(StringIO()):
            verify.verify(report)
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["shared"]["prior_repaired"]), 47)
        for host in ("cpu", "gpu"):
            rows = report["hosts"][host]
            self.assertIn("no increase in complete topics", rows["failures"])
            self.assertEqual(rows["prior"]["edited"]["final_lost"], [])
            edited = rows["fresh"]["edited"]
            self.assertEqual(len(edited["correct"]), 113)
            self.assertTrue(all(k.startswith("name-") for k in edited["gains"]))
        for key in ["answers", "inputs", "runs"]:
            run = name_report.load("gpu", "new")
            if key == "answers":
                run["answers"][0]["text"] = "tampered"
            if key == "inputs":
                run["inputs"]["name-1"][0][0] += 1
            if key == "runs":
                del run["runs"]["removed"]
            with self.assertRaises(AssertionError):
                verify.verify_file(run, "gpu", "new", set())
