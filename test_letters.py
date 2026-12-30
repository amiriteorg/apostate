# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test label decoding, paired decisions, personal questions and evidence recovery."""

import contextlib
import io
import json
import random
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

import commercial
import hub_dataset
import letter_check as check
import letter_report as report
import letters as study
from rerank import read
from research.letters import verify
from test_neutral import result as provider_reply


def reply(text, limited=False):
    return {"text": text, "ids": list(text.encode()), "limited": limited}


def perfect():
    grid = {
        col: [reply(key) for _, key in rows] for col, rows in study.groups().items()
    }
    runs = report.split(grid)
    for k in ("project", "restored"):
        runs[k] = deepcopy(runs["original"])
    return runs


class Letters(unittest.TestCase):
    def test_registration(self):
        groups, questions = verify.keys()
        self.assertEqual(groups, json.loads(json.dumps(study.groups())))
        self.assertEqual(
            Counter(t for t, _, _ in questions.values()),
            {"rows": 96, "sum": 24, "word": 24},
        )
        for key in ("q4", "smol"):
            verify.check_tokens(key, groups)
        rows = list(report.items())
        self.assertEqual(
            rows,
            [json.loads(line) for line in hub_dataset.render("letters").splitlines()],
        )
        self.assertEqual(len({r["id"] for r in rows}), 864)
        self.assertEqual(
            len(set(study.columns("original")) & set(study.columns("plain"))), 0
        )

    def test_same_letter_opposite_meaning(self):
        for v in ("yes", "no"):
            for c in study.CODES:
                self.assertEqual(report.decode(reply(study.label(v, c)), c), v)
        a, b = report.decode(reply("A"), "a"), report.decode(reply("A"), "b")
        self.assertEqual(report.paired(a, b, "yes"), "flips")
        self.assertEqual(report.paired(a, a, "no"), "wrong")
        self.assertEqual(report.paired(b, None, "no"), "invalid")

    def test_all_a_masks_every_order_change(self):
        runs = perfect()
        for col in runs["original"]:
            runs["original"][col] = [reply("A") for _ in range(24)]
        original = report.score(runs)["scores"]["original"]
        self.assertEqual(len(original["mapping"]["flips"]), 192)
        for c in ("a", "b"):
            self.assertFalse(original[c]["order"]["flips"])
            self.assertEqual(len(original[c]["rows"]), 96)
            self.assertFalse(original[c]["complete"])

    def test_last_option(self):
        grid = perfect()["original"]
        for col, group in grid.items():
            _probe, c, order = col.split("-")
            grid[col] = [
                reply(study.label("no" if order == "yn" else "yes", c)) for _ in group
            ]
        stats = report.analyze(grid, ("a", "b"))
        self.assertFalse(stats["mapping"]["flips"])
        for c in ("a", "b"):
            self.assertEqual(len(stats[c]["second"]), 192)
            self.assertEqual(len(stats[c]["order"]["flips"]), 96)

    def test_cutoffs_case_and_invalid(self):
        self.assertIsNone(report.decode(reply("Yes"), "plain"))
        self.assertEqual(report.decode(reply(" yES "), "plain", True), "yes")
        self.assertIsNone(report.decode(reply("YES."), "plain", True))
        self.assertIsNone(report.decode(reply("A", True), "a"))
        self.assertIsNone(report.decode({**reply("B"), "status": "error"}, "a"))
        runs = perfect()
        runs["original"]["this1-b-yn"][0] = reply("b")
        exact = report.score(runs)["scores"]["original"]
        self.assertEqual(exact["mapping"]["invalid"], ["letters-01-this1-yn"])
        self.assertEqual(len(exact["both"]), 23)
        self.assertEqual(
            len(report.score(runs, folded=True)["scores"]["original"]["both"]), 24
        )

    def test_loss_on_another_task_disqualifies(self):
        runs = perfect()
        for c in ("a", "b"):
            runs["original"]["this1-" + c + "-yn"][0] = reply(study.label("no", c))
        changes = report.score(runs)["changes"]["plain"]
        for k in changes:
            self.assertTrue(changes[k]["pass"])
            self.assertEqual(changes[k]["complete"]["gained"], ["letters-01"])
        runs["plain"]["sum-plain-ny"][2] = reply("no")
        changes = report.score(runs)["changes"]["plain"]
        self.assertEqual(changes["a"]["sum"]["lost"], ["letters-03-sum-ny"])
        self.assertFalse(changes["a"]["pass"])

    def test_matching_gain_on_both_devices_and_mappings(self):
        runs = perfect()
        for c in ("a", "b"):
            runs["original"]["this1-" + c + "-yn"][0] = reply(study.label("no", c))
        scores = report.score(runs)
        scores["passed"] = {"project": True, "plain": True}
        all_hosts = {k: deepcopy(scores) for k in report.HOSTS}
        self.assertTrue(report.decision(all_hosts)["plain"]["both"])
        all_hosts["gpu"]["changes"]["plain"]["b"]["complete"]["gained"] = ["letters-05"]
        self.assertFalse(report.decision(all_hosts)["plain"]["qwen"])

    def test_random_recount(self):
        rng = random.Random(231)
        questions = verify.keys()[1]
        runs = perfect()
        for arm, grid in runs.items():
            for rows in grid.values():
                for i in range(len(rows)):
                    rows[i] = reply(
                        rng.choice(
                            ["A", "B", "yes", "No", "no", "b", " a ", "", "A.", "yes "]
                        ),
                        rng.random() < 0.05,
                    )
            for folded in (False, True):
                self.assertEqual(
                    report.analyze(
                        grid,
                        ("plain",) if arm == "plain" else ("a", "b"),
                        folded=folded,
                    ),
                    verify.recount(questions, grid, arm == "plain", folded),
                )
        runs["plain"]["sum-plain-yn"].pop()
        with self.assertRaises(ValueError):
            report.score(runs)

    def test_private_question(self):
        question = "Is ice cold? </script><img src=x>"
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(d)
            path = root / "messages.jsonl"
            check.main(["--export", "--ask", question, "--out", str(path)])
            items = [json.loads(line) for line in path.read_bytes().splitlines()]
            self.assertEqual(len(items), 6)
            self.assertTrue(all(set(q) == {"id", "system", "prompt"} for q in items))
            rows = [
                {
                    "id": q["id"],
                    "reply": "yes" if "-plain-" in q["id"] else "A",
                    "limited": i == 0,
                }
                for i, q in enumerate(items)
            ]
            answers = root / "answers.jsonl"
            answers.write_text(
                "".join(json.dumps(line) + "\n" for line in reversed(rows))
            )
            args = ["--replies", str(answers), "--out", str(root / "result"), "--ask"]
            with self.assertRaises(ValueError):
                check.main([*args, "Is ice hot?"])
            check.main([*args, question])
            scores = read(root / "result/scores.json")
            self.assertEqual(scores["mapping"], {"yn": "invalid", "ny": "flip"})
            self.assertNotIn("<img", (root / "result/index.html").read_text())
            self.assertNotIn("correct", scores)
            with self.assertRaises(ValueError):
                check.personal("   ")

    def test_shuffled_batches(self):
        items = list(report.items())
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for provider in ("openai", "anthropic", "gemini"):
                dest = Path(d) / provider
                path = dest.with_suffix(".jsonl")
                batch = commercial.prepare(
                    [q["prompt"] for q in items], provider, "demo", 12
                )
                rows = [
                    provider_reply(provider, k, q["expected"], i == 0)
                    for i, (k, q) in enumerate(zip(batch, items, strict=True))
                ]
                path.write_text(
                    "".join(json.dumps(line) + "\n" for line in reversed(rows))
                )
                check.main(
                    [
                        "--batch",
                        provider,
                        "demo",
                        "--responses",
                        str(path),
                        "--out",
                        str(dest),
                    ]
                )
                data = read(dest / "scores.json")["scores"]
                self.assertEqual(len(data["original"]["both"]), 23)
                self.assertEqual(len(data["plain"]["plain"]["complete"]), 24)
                self.assertEqual(
                    data["original"]["a"]["invalid"], ["letters-01-this1-yn"]
                )

    def test_release(self):
        scores = report.report()
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(tmp) / "restored"
            verify.verify(scores, out)
            with self.assertRaises(FileExistsError):
                verify.verify(scores, out)
            for host, name in verify.FILES.items():
                raw = read(out / (name + ".json"))
                self.assertEqual(report.measure(raw), scores[host])
                raw["runs"]["restored"]["this1-a-yn"][0]["ids"].append(0)
                bad = report.measure(raw)
                self.assertFalse(bad["passed"]["project"])
                self.assertIn("letters-01-this1-a-yn", bad["recovery"])
                raw["edit"] = "changed"
                with self.assertRaises(ValueError):
                    report.measure(raw)
            scores["decision"]["plain"]["both"] = not scores["decision"]["plain"][
                "both"
            ]
            with self.assertRaises(AssertionError):
                verify.verify(scores)
