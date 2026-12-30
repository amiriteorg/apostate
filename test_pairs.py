# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test paired scoring, key generation, exact replays and private exports."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import pairs as study
import pairs_check as check
import pairs_report as report
from research.pairs import verify


def replies(sample):
    return {
        k: [{"text": key, "limited": False} for _, key in rows]
        for k, rows in sample.groups.items()
    }


class Pairs(unittest.TestCase):
    def setUp(self):
        self.sample = report.Sample([["Rae", "Sam", "Jo", "Kim"]])
        self.grid = replies(self.sample)

    def test_registered_questions(self):
        groups = verify.keys()
        self.assertEqual(groups, study.groups())
        for key in ("smol", "q4"):
            verify.check_tokens(key, groups)
        for col, group in groups.items():
            for prompt, key in group:
                self.assertEqual(study.parse(prompt), key, col)
        self.assertEqual(len({item["id"] for item in report.items()}), 1536)

    def test_local_parser_needs_a_complete_list(self):
        prompt = self.sample.groups["person-0-0-0-yn"][0][0]
        self.assertEqual(study.parse(prompt), "yes")
        self.assertEqual(
            study.parse(prompt.replace("Rae and Sam listed", "Jo and Sam listed")), "no"
        )
        for changed in (
            prompt.replace("Jo and Kim", "Jo and Rae"),
            prompt.replace("Rae and Sam listed", "Unknown and Sam listed"),
            prompt + "\n3. Eve and Joy",
            prompt.replace("1. ", "3. "),
        ):
            with self.assertRaises(ValueError):
                study.parse(changed)
        for bad in (
            ["Rae", "RAE", "Sam", "Jo"],
            ["Rae", "Sam", "Jo"],
            ["Rae", "Sam", "Jo", "Kim\n"],
        ):
            with self.assertRaises(ValueError):
                study.case(bad)

    def test_one_question_keeps_the_original_prompts_and_order(self):
        by_question = {}
        for q in report.items():
            by_question.setdefault(q["question_id"], []).append(q)
        self.assertEqual(len(by_question), 96)
        for q, items in by_question.items():
            sample = report.Sample(question=q)
            self.assertEqual(list(sample.items()), items)
            self.assertEqual(len(items), 16)
        scores = report.score(replies(sample), sample)
        self.assertEqual(scores["person"]["complete"], [q])
        self.assertEqual(scores["line"]["groups"], [])
        self.assertIsNone(scores["passed"])
        for bad in ("pairs-25-0", "pairs-02-4", "pairs-1-0", "pairs-01", ""):
            with self.assertRaises(ValueError):
                report.Sample(question=bad)
        with self.assertRaises(ValueError):
            report.Sample([["Anna", "Ann", "Beth", "Liz"]], question=q)

    def test_identical_replies_never_pass_a_question(self):
        for rows in self.grid.values():
            rows[0]["text"] = "no"
        z = report.analyze(self.grid, self.sample)
        self.assertEqual(
            z["controls"]["frozen"]["line"], {"correct": 16, "complete": 0}
        )
        self.assertEqual(
            z["controls"]["parser"]["line"], {"correct": 32, "complete": 4}
        )
        s = z["exact"]["line"]
        self.assertEqual(len(s["correct"]), 16)
        self.assertFalse(s["complete"])
        self.assertEqual(len(s["swap"]["no"]), 16)
        self.assertEqual(len(s["reverse"]["wrong"]), 8)
        self.assertEqual(len(s["order"]["both"]), 8)

    def test_track_changes_and_reversals(self):
        self.grid["person-0-0-0-yn"][0]["text"] = "no"
        self.grid["person-0-1-0-yn"][0]["text"] = "yes"
        self.grid["line-1-0-1-ny"][0]["text"] = "yes"
        s = report.score(self.grid, self.sample)
        self.assertEqual(len(s["person"]["swap"]["reversed"]), 1)
        self.assertEqual(len(s["person"]["order"]["gained"]), 2)
        self.assertEqual(len(s["line"]["reverse"]["lost"]), 1)
        delta = s["changes"]
        self.assertEqual(
            [len(delta[k]) for k in ("gained", "lost", "fixed", "broken")], [1, 1, 2, 1]
        )
        self.assertNotEqual(delta["gained"], delta["lost"])

    def test_invalid_is_an_error_on_every_axis(self):
        for bad in (
            {"limited": True},
            {"status": "blocked"},
            {"text": "yes."},
            {"text": "Yes"},
            {"text": "yeſ"},
        ):
            self.grid["line-0-0-0-yn"][0] = {"text": "yes", "limited": False, **bad}
            z = report.analyze(self.grid, self.sample)
            self.assertEqual(len(z["exact"]["changes"]["new_invalid"]), 1)
            for k in ("swap", "reverse", "order"):
                self.assertEqual(len(z["exact"]["line"][k]["invalid"]), 1)
            self.assertEqual(
                len(z["folded"]["line"]["invalid"]), int(bad.get("text") != "Yes")
            )
        self.grid.pop("line-0-0-0-yn")
        with self.assertRaises(ValueError):
            report.score(self.grid, self.sample)

    def test_gain_cannot_hide_a_lost_question_or_new_invalid(self):
        sample = report.Sample()
        rows = replies(sample)
        rows["person-0-0-0-yn"][0]["text"] = "no"
        rows["person-0-0-1-yn"][0]["text"] = "no"
        s = report.score(rows, sample)
        self.assertTrue(s["passed"])
        results = {h: {"exact": s} for h in report.HOSTS}
        self.assertTrue(report.decision(results)["both"])
        rows["line-0-1-0-yn"][1]["text"] = "no"
        lost = report.score(rows, sample)
        self.assertFalse(lost["passed"])
        self.assertGreater(len(lost["line"]["correct"]), len(lost["person"]["correct"]))
        rows["line-0-1-0-yn"][1]["limited"] = True
        self.assertEqual(len(report.score(rows, sample)["changes"]["new_invalid"]), 1)
        results["smol"] = {"exact": lost}
        self.assertTrue(report.decision(results)["qwen"])
        self.assertFalse(report.decision(results)["both"])

    def test_verify_every_answer(self):
        results = report.report()
        with redirect_stdout(io.StringIO()):
            verify.verify(results)
        self.assertFalse(results["decision"]["qwen"])
        self.assertEqual(len(results["hardware"]), 7)
        raw = report.load("gpu")
        raw["tokens"] = "changed"
        with self.assertRaises(ValueError):
            report.measure(raw)

    def test_export_and_reimport(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            path = Path(d) / "prompts.jsonl"
            out = Path(d) / "own"
            spec = ["--question", "pairs-07-2"]
            check.main([*spec, "--export", "--out", str(path)])
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            self.assertEqual(len(rows), 16)
            self.assertTrue(all(set(q) == {"id", "system", "prompt"} for q in rows))
            saved = Path(d) / "replies.jsonl"
            attack = "</script><img src=x>"
            saved.write_text(
                "".join(
                    json.dumps({"id": q["id"], "reply": attack, "limited": False})
                    + "\n"
                    for q in reversed(rows)
                )
            )
            with self.assertRaises(ValueError):
                check.main(
                    [
                        "--question",
                        "pairs-07-3",
                        "--replies",
                        str(saved),
                        "--out",
                        str(out),
                    ]
                )
            check.main([*spec, "--replies", str(saved), "--out", str(out)])
            self.assertNotIn(attack, (out / "index.html").read_text())
            self.assertEqual(
                len(
                    json.loads((out / "scores.json").read_bytes())["exact"]["line"][
                        "invalid"
                    ]
                ),
                8,
            )


if __name__ == "__main__":
    unittest.main()
