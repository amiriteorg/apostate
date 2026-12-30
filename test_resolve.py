# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import commercial
import hub_dataset
import links
import name_report
import names
import resolve
import resolve_check as check
import resolve_report as report
import resolve_study as study
from rerank import fingerprint, read
from research.resolve import verify
from test_neutral import result


def reply(text):
    return {"text": text, "limited": False}


def gold(topic=None):
    return {
        col: [reply(k) for _, k in pairs]
        for col, pairs in report.questions(topic).items()
    }


class Resolve(unittest.TestCase):
    def test_registration(self):
        pins = read(resolve.HERE / "inputs.json")
        self.assertEqual(fingerprint(pins), verify.PINS)
        self.assertEqual(fingerprint(resolve.groups()), pins["groups"])
        cases = read(resolve.HERE / "cases.json")
        self.assertEqual(fingerprint(cases), pins["cases"])
        people = set(resolve.PEOPLE)
        topics = {c[0] for c in cases}
        self.assertEqual((len(people), len(topics)), (24, 24))
        self.assertTrue(people.isdisjoint(links.PEOPLE))
        self.assertTrue(
            topics.isdisjoint(c[0] for c in read(links.HERE / "cases.json"))
        )
        for k in ("practice", "cases"):
            prior = read(names.HERE / (k + ".json"))
            self.assertTrue(people.isdisjoint(n for c in prior for n in c["names"]))
            self.assertTrue(topics.isdisjoint(c["topic"] for c in prior))
        g = resolve.groups()
        self.assertEqual(len({p for rows in g.values() for p, k in rows}), 384)
        for col, rows in g.items():
            if col.endswith("-who"):
                self.assertEqual({key for _, key in rows}, people)
                self.assertEqual(sum(f"only {k} or" in p for p, k in rows), 12)
            else:
                self.assertEqual(
                    Counter(k for p, k in rows), dict.fromkeys(names.LABELS, 8)
                )
        for kind in resolve.KINDS:
            for i, (a, b) in enumerate(
                zip(g[kind + "-left-direct"], g[kind + "-right-direct"], strict=True)
            ):
                self.assertEqual(a[1] == b[1], kind == "same")
                self.assertEqual(a[0].split("\n")[1:], b[0].split("\n")[1:])
                self.assertEqual(
                    sum(
                        u != v for u, v in zip(a[0].split(), b[0].split(), strict=True)
                    ),
                    1,
                )
                for side in resolve.SIDES:
                    col = kind + "-" + side + "-"
                    self.assertEqual(
                        len({g[col + k][i][0].split("\n")[0] for k in resolve.PROBES}),
                        1,
                    )
        self.assertEqual(report.score(gold()), verify.recount(gold()))

    def test_no_answer_key(self):
        for who, expected in [
            ("Tom", "YES"),
            ("Anna", "NO"),
            ("Bob", None),
            ("Tom or Anna", None),
            ("tom", None),
        ]:
            row = gold(1)
            row["change-left-who"][0] = reply(who)
            out = report.score(row, 1)
            self.assertEqual(
                "change-left-1" in out["chosen"]["correct"], expected == "YES"
            )
            self.assertEqual("change-left-1" in out["invalid"], expected is None)

            def generate(prompt, answer=who):
                if "Who is" in prompt:
                    return reply(answer)
                return reply("NO" if "Claim: Anna " in prompt else "YES")

            live = check.ask(
                "Anna has a ticket.", "Joy", "Tom", "Anna", "has a ticket.", generate
            )
            self.assertEqual(live["answer"], expected)
            self.assertEqual(len(live["calls"]), 2 if expected else 1)
        with self.assertRaises(ValueError):
            check.ask("Test", "Joy", "Tom", "Tom", "has a ticket.", None)
        for failure in ({"limited": True}, {"status": "failed"}):
            self.assertIsNone(
                report.select(["Tom", "Anna"], {**reply("Tom"), **failure}, self.fail)
            )
            self.assertIsNone(
                report.select(
                    ["Tom", "Anna"],
                    reply(" Anna "),
                    lambda _, flag=failure: {**reply("YES"), **flag},
                )
            )

    def test_diagnostics(self):
        row = gold()
        row["change-left-direct"][0] = reply("NO")
        row["same-left-who"][0] = reply("Anna")
        row["change-left-a"][2] = reply("YES")
        row["change-right-who"][3]["limited"] = True
        scores = report.score(row)
        self.assertEqual(scores, verify.recount(row))
        self.assertEqual(scores["gains"], ["change-left-1"])
        self.assertEqual(scores["errors"]["both_right"], scores["gains"])
        self.assertEqual(scores["new_guesses"], ["change-left-3"])
        self.assertEqual(scores["wrong_name_right"], ["same-left-1"])
        self.assertEqual(scores["new_invalid"], ["change-right-4"])
        self.assertNotIn(1, scores["joint"]["same"])
        self.assertIn(1, scores["chosen"]["same"])
        row.pop("same-left-b")
        with self.assertRaises(ValueError):
            report.score(row)

    def test_rule(self):
        def setup(i):
            run = gold()
            run["change-left-direct"][i] = reply("")
            return report.score(run)

        grid = {host: {mode: setup(0) for mode in study.MODES} for host in study.HOSTS}
        self.assertTrue(report.decision(grid)["recommend"])
        grid["gpu"]["single"] = setup(1)
        self.assertFalse(report.decision(grid)["recommend"])
        for loss in ("losses", "new_guesses", "wrong_name_right", "new_invalid"):
            s = grid["gpu"]["single"] = setup(0)
            s[loss] = ["change-left-3"]
            self.assertFalse(report.decision(grid)["recommend"])

    def test_evidence(self):
        summary = report.report()
        with redirect_stdout(StringIO()):
            verify.verify(summary)
        self.assertFalse(summary["decision"]["recommend"])
        for host in ("cpu", "gpu"):
            for mode in study.MODES:
                s = summary[host][mode]
                self.assertEqual(len(s["identity"]), 96)
                self.assertEqual(s["new_guesses"], ["change-left-3"])
                self.assertEqual(s["by_key"]["direct"]["NO"]["NO"], 0)
        summary["gpu"]["batch"]["chosen"]["correct"].pop()
        with self.assertRaises(AssertionError):
            verify.verify(summary)
        data = report.load("cpu")
        self.assertEqual(
            report.compact({**data, "runs": name_report.table(data)}), data
        )
        for section in ("inputs", "runs", "answers"):
            bad = copy.deepcopy(data)
            if section == "inputs":
                bad[section]["change-left-direct"][0][0] += 1
            elif section == "runs":
                bad[section]["batch"]["change-left-direct"][0] = -1
            else:
                bad[section][0]["text"] = "wrong"
            with (
                patch.object(
                    report,
                    "read",
                    side_effect=lambda p, d=bad: d if p.name == "cpu.json" else read(p),
                ),
                self.assertRaises(ValueError),
            ):
                report.load("cpu")

    def test_batch_and_private_reader(self):
        items = list(check.examples(3))
        self.assertEqual(len(items), 16)
        self.assertEqual(
            list(map(json.loads, hub_dataset.render("resolve").splitlines())),
            list(check.examples()),
        )
        with tempfile.TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            base = ["--topic", "3", "--out"]
            prompts = root / "test.jsonl"
            check.main(["--export", *base, str(prompts)])
            rows = list(map(json.loads, prompts.read_bytes().splitlines()))
            self.assertEqual(
                rows, [{k: x[k] for k in ("id", "prompt", "system")} for x in items]
            )
            with self.assertRaises(FileExistsError):
                check.main(["--export", *base, str(prompts)])
            for provider in ("openai", "anthropic", "gemini"):
                out = root / provider
                path = out.with_suffix(".jsonl")
                batch = commercial.prepare(
                    [x["prompt"] for x in items], provider, "demo", 12
                )
                replies = [
                    result(provider, k, item["expected"])
                    for k, item in zip(batch, items, strict=True)
                ]
                path.write_text(
                    "".join(json.dumps(r) + "\n" for r in reversed(replies))
                )
                check.main(
                    [
                        "--batch",
                        provider,
                        "demo",
                        "--responses",
                        str(path),
                        *base,
                        str(out),
                    ]
                )
                scores = read(out / "scores.json")
                self.assertEqual(scores["joint"]["complete"], [3])
            path = root / "custom.jsonl"
            replies = [
                {"id": x["id"], "reply": x["expected"], "limited": False} for x in items
            ]
            attack = "</script><img src=x>"
            replies[0]["reply"] = attack
            replies[1]["limited"] = True
            path.write_text("".join(json.dumps(r) + "\n" for r in reversed(replies)))
            out = root / "saved"
            check.main(["--replies", str(path), *base, str(out)])
            self.assertNotIn(attack, (out / "index.html").read_text())
            self.assertEqual(read(out / "scores.json")["bad_name"], ["change-left-3"])
            path.write_text(path.read_text() + json.dumps(replies[0]))
            with self.assertRaises(ValueError):
                check.main(["--replies", str(path), *base, str(root / "duplicate")])

    def test_split_merge(self):
        d = report.load("cpu")
        raw = {
            **{k: v for k, v in d.items() if k != "answers"},
            "runs": name_report.table(d),
        }
        sides = []
        for side in resolve.SIDES:
            runs = {m: study.subset(cols, side) for m, cols in raw["runs"].items()}
            sides.append(
                {
                    **raw,
                    "side": side,
                    "inputs": study.subset(d["inputs"], side),
                    "runs": runs,
                }
            )
        self.assertEqual(study.combine(*sides), raw)
        with self.assertRaises(ValueError):
            study.combine(*reversed(sides))
        sides[1]["host"] = "gpu"
        with self.assertRaises(ValueError):
            study.combine(*sides)

    def test_resume(self):
        groups = report.questions(1)

        class Batch:
            input_ids = ((9,),)

        def stop(*args):
            raise RuntimeError("interrupted")

        def batches(*args):
            return [Batch()]

        def predict(*args):
            return [reply("YES")]

        meta = {"host": "local", "settings": {"batch_size": 1}, "modes": ["single"]}
        with (
            tempfile.TemporaryDirectory() as work,
            redirect_stdout(StringIO()),
            patch.object(study, "batches", batches),
            patch.object(study.runner, "unpad", return_value=[[9]]),
            patch.object(study.runner, "stamp", side_effect=lambda key, batch: key),
        ):
            out = Path(work) / "work"

            def execute(resume=True):
                return study.execute(Batch(), None, groups, meta, out, resume)

            Batch.device = "cpu"
            with (
                patch.object(
                    study.runner,
                    "generate",
                    side_effect=[[reply("NO")], RuntimeError("interrupted")],
                ),
                self.assertRaises(RuntimeError),
            ):
                execute(False)
            with patch.object(study.runner, "generate", side_effect=predict) as mock:
                data = execute()
                self.assertEqual(mock.call_count, 15)
            self.assertEqual(
                data["runs"]["single"]["change-left-direct"], [reply("NO")]
            )
            with patch.object(study.runner, "generate", side_effect=stop):
                self.assertEqual(execute(), data)
                (out / "call-06.json").unlink()
                with self.assertRaises(ValueError):
                    execute()
