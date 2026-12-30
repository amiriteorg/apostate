# SPDX-License-Identifier: AGPL-3.0-or-later
"""Protect the fit/test split, paired scoring and removable first-token edit."""

import contextlib
import functools
import importlib.util
import io
import json
import operator
import random
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import commercial
import hub_dataset
import order_case
import order_check
import order_report as report
import order_study as study
from rerank import fingerprint, read
from research.order import verify
from test_neutral import result as provider_reply


def reply(text, limited=False):
    return {"text": text, "ids": list(text.encode()), "limited": limited}


def perfect():
    return {
        col: [reply(v) for _, v in group]
        for col, group in {**study.groups(), **study.checks()}.items()
    }


class Order(unittest.TestCase):
    def test_registered_inputs(self):
        rows, train, inputs = verify.keys()
        self.assertEqual(list(report.items()), rows)
        self.assertEqual(
            rows, [json.loads(r) for r in hub_dataset.render("order").splitlines()]
        )
        self.assertEqual(study.practice(), train)
        self.assertEqual(study.evaluation(), inputs)
        self.assertEqual(
            len(set(functools.reduce(operator.iadd, train.values(), []))), 192
        )
        self.assertFalse(
            set(functools.reduce(operator.iadd, train.values(), []))
            & set(functools.reduce(operator.iadd, inputs.values(), []))
        )
        self.assertEqual(
            Counter(q["expected"] for q in rows if q["task"] == "rows"),
            {"YES": 384, "NO": 384},
        )
        self.assertEqual(
            Counter(q["task"] for q in rows), {"rows": 768, "sum": 48, "copy": 24}
        )
        for key in ["q4", "smol"]:
            self.assertEqual(
                fingerprint(read(study.HERE / (key + "-inputs.json"))),
                read(study.HERE / "inputs.json")[key]["tokens"],
            )

    def test_format_pairs(self):
        groups = order_case.groups()
        self.assertEqual(
            verify.followup(verify.keys()[0]),
            {k: [t for t, v in batch] for k, batch in groups.items()},
        )
        base = perfect()
        extra = {k: [reply(v) for _, v in batch] for k, batch in groups.items()}
        extra["title-this1yn-listed-1"][0] = reply("YES")
        extra["lower-this1yn-listed-1"][1] = reply("no.")
        extra["lower-this1yn-listed-1"][2] = reply("yes")
        extra["lower-sum-yn"][0] = reply("yes", True)
        s = report.spellings(base, extra)
        self.assertEqual(s, verify.case_scores(list(report.items()), base, extra))
        self.assertEqual(len(s["title"]["strict"]["perfect"]), 191)
        self.assertEqual(len(s["title"]["folded"]["perfect"]), 192)
        self.assertEqual(len(s["validity"]), 2)
        self.assertEqual(s["flips"], ["order-03-this1yn-listed-1"])

    def test_blind_export(self):
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(d) / "questions.jsonl"
            cmd = ["--export", "--out", str(path)]
            self.assertEqual(order_check.main(cmd), 0)
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            self.assertEqual(len({q["id"] for q in rows}), 840)
            self.assertEqual(len({q["prompt"] for q in rows}), 840)
            self.assertTrue(all(set(q) == {"id", "system", "prompt"} for q in rows))
            with self.assertRaises(FileExistsError):
                order_check.main(cmd)

    def test_always_no(self):
        grid = {k: [reply(" NO ")] * 24 for k in study.evaluation()}
        s = report.score(grid)
        self.assertEqual(s, verify.recount(list(report.items()), grid))
        self.assertEqual(len(s["patterns"]["no"]), 192)
        self.assertEqual(len(s["rows"]), 384)
        self.assertEqual(s["yn"], s["ny"])
        self.assertEqual(len(s["ties"]), 24)
        self.assertFalse(s["flips"])
        self.assertFalse(s["patterns"]["correct"])

    def test_flips_can_resolve_either_way_or_become_invalid(self):
        old = perfect()
        old["this1yn-listed-1"][0] = reply("NO")
        a = report.score(old)
        new = perfect()
        tag = "order-01-listed-present-1-this"
        self.assertEqual(report.compare(a, report.score(new))["flip_to_right"], [tag])
        for order in ("yn", "ny"):
            new["this1" + order + "-listed-1"][0] = reply("NO")
        delta = report.compare(a, report.score(new))
        self.assertEqual(delta["flip_to_wrong"], [tag])
        self.assertFalse(delta["flip_to_right"])
        new["this1ny-listed-1"][0] = reply("NO", True)
        delta = report.compare(a, report.score(new))
        self.assertFalse(delta["flip_to_wrong"] or delta["flip_to_right"])
        self.assertEqual(len(delta["new_invalid"]), 1)

    def test_decision_boundary(self):
        calls = {k: perfect() for k in study.ARMS}
        for n in range(12):
            calls["original"]["this1ny-listed-2"][n] = reply("YES")
            calls["original"]["this2ny-listed-1"][n] = reply("YES")
        self.assertFalse(report.measure(calls)["replicated"])
        for col in ("this1ny-listed-2", "this1ny-listed-1"):
            calls["original"][col][12] = reply("YES")
        self.assertTrue(report.measure(calls)["replicated"])

    def test_only_a_clean_gain_passes(self):
        runs = {k: perfect() for k in study.ARMS}
        for phase in ("original", "sham", "restored"):
            runs[phase]["this1yn-listed-1"][0] = reply("NO")
        s = report.measure(runs)
        self.assertTrue(s["keep"])
        self.assertEqual(
            s["changes"]["project"]["gains"], ["order-01-listed-present-1"]
        )
        self.assertTrue(report.decision(dict.fromkeys(report.HOSTS, s))["keep_both"])
        separate = dict.fromkeys(report.HOSTS, s)
        separate["gpu"] = deepcopy(s)
        separate["gpu"]["changes"]["project"]["gains"] = ["order-05-listed-present-1"]
        self.assertFalse(report.decision(separate)["keep_qwen"])
        runs["project"]["copy"][1] = reply("wrong")
        runs["restored"]["sum-yn"][0]["ids"].append(1)
        s = report.measure(runs)
        self.assertFalse(s["keep"])
        self.assertFalse(s["gates"]["checks"])
        self.assertEqual(s["recovery"], ["order-01-sum-yn"])

    def test_tied_totals_preserve_gains_and_losses(self):
        old = perfect()
        new = deepcopy(old)
        old["this1yn-listed-1"][0] = reply("NO")
        new["this1yn-listed-1"][2] = reply("NO", True)
        change = report.compare(report.score(old), report.score(new))
        self.assertEqual(change["losses"], ["order-03-listed-present-1"])
        self.assertEqual(len(change["gains"]), 1)
        self.assertEqual(change["new_invalid"], ["order-03-this1yn-listed-1"])

    def test_recount_arbitrary_replies(self):
        runs = {arm: perfect() for arm in study.ARMS}
        rng = random.Random(8261)
        for grid in runs.values():
            for rows in grid.values():
                for i in range(len(rows)):
                    rows[i] = reply(
                        rng.choice(["YES", "NO", "NO", " YES ", "NO.", "", "yes"]),
                        rng.random() < 0.05,
                    )
        self.assertEqual(
            report.measure(runs), verify.measure(list(report.items()), runs)
        )
        runs["original"]["copy"].pop()
        with self.assertRaises(ValueError):
            report.measure(runs)

    def test_saved_and_provider_replies(self):
        items = list(report.items())
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for provider in ("saved", "openai", "anthropic", "gemini"):
                dest = Path(d) / provider
                path = dest.with_suffix(".jsonl")
                batch = (
                    commercial.prepare(
                        [q["prompt"] for q in items], provider, "demo", 12
                    )
                    if provider != "saved"
                    else None
                )
                if batch:
                    rows = [
                        provider_reply(provider, k, q["expected"], i == 0)
                        for i, (k, q) in enumerate(zip(batch, items, strict=True))
                    ]
                    args = ["--batch", provider, "demo", "--responses", str(path)]
                else:
                    rows = [
                        {"id": q["id"], "reply": q["expected"], "limited": i == 0}
                        for i, q in enumerate(items)
                    ]
                    args = ["--replies", str(path)]
                path.write_text("".join(json.dumps(x) + "\n" for x in reversed(rows)))
                self.assertEqual(order_check.main(args + ["--out", str(dest)]), 0)
                data = read(dest / "scores.json")
                self.assertEqual(len(data["patterns"]["correct"]), 191)
                self.assertEqual(data["invalid"], ["order-01-this1yn-listed-1"])
                self.assertTrue((dest / "index.html").is_file())

    def test_release(self):
        s = report.report()
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(tmp) / "inputs"
            verify.verify(s, path)
            self.assertEqual(
                {q.stem for q in path.iterdir()}, set(verify.FILES.values())
            )
            with self.assertRaises(FileExistsError):
                verify.verify(s, path)
            for h in report.HOSTS:
                replay = report.replay(path / (verify.FILES[h] + ".json"))
                self.assertTrue(replay.pop("published_edit"))
                replay.pop("edit")
                self.assertEqual(replay, s[h])
            s["decision"]["both"] = not s["decision"]["both"]
            with self.assertRaises(AssertionError):
                verify.verify(s)
            bad = read(study.HERE / "gpu.json")
            bad["answers"][0]["text"] = "wrong"
            with (
                patch.object(
                    verify,
                    "load",
                    side_effect=lambda key: (
                        bad if key == "gpu" else read(study.HERE / (key + ".json"))
                    ),
                ),
                self.assertRaises(AssertionError),
            ):
                verify.raw("gpu", study.evaluation())


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "Requires the local model dependencies",
)
class Projection(unittest.TestCase):
    def test_first_prediction_only_and_removal(self):
        import torch

        x = torch.tensor(
            [[[7.0, 3.0, 5.0], [4.0, 5.0, 8.0]], [[7.0, 3.0, 5.0], [1.0, 2.0, 3.0]]]
        )
        head = torch.nn.Identity()
        pair = torch.tensor([1.0, 0.0, 0.0]), torch.tensor(2.0)
        with study.install(head, pair, "project"):
            adjusted = head(x)
            self.assertTrue(torch.equal(x, head(x)))
        self.assertTrue(torch.equal(x[:, 0], adjusted[:, 0]))
        self.assertEqual(adjusted[:, -1, 0].tolist(), [2.0, 2.0])
        self.assertEqual(x[:, -1, 0].tolist(), [4.0, 1.0])
        with study.install(head, pair, "sham"):
            sham = head(x)
        self.assertTrue(torch.equal((sham - x).norm(dim=2), (adjusted - x).norm(dim=2)))
        self.assertFalse(torch.equal(sham, adjusted))
        with self.assertRaises(RuntimeError), study.install(head, pair, "project"):
            raise RuntimeError("interrupted")
        self.assertTrue(torch.equal(x, head(x)))
        with self.assertRaises(ValueError), study.install(head, pair, "project"):
            pass
        self.assertEqual(len(head._forward_pre_hooks), 0)

    def test_serialization_and_mismatch(self):
        import torch

        values = {"axis": torch.tensor([0.0, 1.0]), "center": torch.tensor(3.0)}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "order.safetensors"
            study.save(p, values, "base")
            self.assertTrue(torch.equal(study.load(p, "base", 2)[0], values["axis"]))
            with self.assertRaises(ValueError):
                study.load(p, "other", 2)
            with self.assertRaises(ValueError):
                study.load(p, "base", 3)
            bad = Path(d) / "damaged.safetensors"
            study.save(bad, {**values, "center": torch.tensor(float("nan"))}, "base")
            with self.assertRaises(ValueError):
                study.load(bad, "base", 2)
