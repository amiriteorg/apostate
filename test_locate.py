# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regression tests for the copy, comparison and verdict study."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import locate as s
import locate_check as check
import locate_report as r
from research.locate import verify


def perfect(records):
    return {
        col: [{"text": key, "limited": False} for _, key in rows]
        for col, rows in s.groups(records).items()
    }


class Locate(unittest.TestCase):
    def setUp(self):
        self.example = ["Anna", "Ann", "Jess", "Kim"]
        self.cases = [s.case(self.example, row=2)]
        self.grid = perfect(self.cases)

    def test_prompts(self):
        self.assertEqual(verify.keys(), s.groups())
        for model in ("smol", "q4"):
            verify.check_tokens(model, s.groups())
        self.assertEqual(len({x["id"] for x in r.items()}), 768)
        for k, rows in s.groups().items():
            if k.startswith("copy"):
                self.assertTrue(all("same person" not in q for q, _ in rows))
            elif k.startswith("same"):
                self.assertTrue(all("row" not in q for q, _ in rows))
            else:
                self.assertEqual(sum(v == "yes" for _, v in rows), 12)

    def test_private_validation(self):
        for names in (
            ["Ann", "ann", "B", "C"],
            ["A", "B", "C", ""],
            self.example[:3],
            ["A", "B", "C", "D\nE"],
        ):
            with self.assertRaises(ValueError):
                s.case(names)
        with self.assertRaises(ValueError):
            s.case(self.example, row=3)
        with self.assertRaises(ValueError):
            r.score({}, self.cases)

    def test_perfect_and_costs(self):
        a = r.score(self.grid, self.cases)
        self.assertFalse(any(a["passed"].values()))
        self.assertEqual(
            [a["costs"][k]["calls"] for k in r.METHODS], [8, 8, 8, 4, 6, 2]
        )
        for method in a["methods"].values():
            self.assertEqual(len(method["correct"]), 8)
            self.assertEqual(len(method["complete"]), 1)

    def test_choose_the_returned_name(self):
        # Even when the names differ, either could correctly imply a negative.
        self.grid["copy-1"][0]["text"] = "Kim"
        self.grid["same-2-yn"][0]["text"] = "yes"
        m = r.score(self.grid, self.cases)["methods"]
        self.assertEqual(len(m["rule"]["wrong_copy"]), 4)
        self.assertEqual(len(m["given"]["correct"]), 8)
        self.assertEqual(len(m["chain"]["wrong_copy"]), 2)
        self.assertEqual(len(m["chain"]["correct"]), 6)
        self.assertEqual(len(m["chain"]["complete"]), 0)

    def test_bad_evidence_stops_the_chain(self):
        for bad in (
            {"limited": True},
            {"status": "error"},
            {"text": "Ann"},
            {"text": "Anna."},
            {"text": "  "},
        ):
            grid = perfect(self.cases)
            grid["copy-0"][0].update(bad)
            a = r.score(grid, self.cases)
            self.assertEqual(len(a["copies"]["invalid"]), 1)
            for k in ("rule", "chain"):
                self.assertEqual(len(a["methods"][k]["invalid"]), 4)
            self.assertEqual(a["costs"]["chain"]["calls"], 4)
            self.assertEqual(len(a["methods"]["given"]["correct"]), 8)

    def test_invalid_is_never_reversed(self):
        self.grid["same-0-ny"][0]["text"] = " Yes "
        self.grid["same-0-yn"][0]["text"] = "yes."
        scores = r.analyze(self.grid, self.cases)
        self.assertEqual(len(scores["exact"]["methods"]["chain"]["invalid"]), 4)
        self.assertEqual(len(scores["folded"]["methods"]["chain"]["invalid"]), 2)
        self.assertEqual(len(scores["exact"]["methods"]["rule"]["correct"]), 8)

    def test_control_and_shared_gains(self):
        self.grid["direct-0-this-yn"][0]["text"] = "no"
        a = r.score(self.grid, self.cases)
        self.assertFalse(a["passed"]["target"])  # tied with repeating the neighbor
        self.grid["other-0-this-yn"][0]["text"] = "no"
        b = r.score(self.grid, self.cases)
        self.assertTrue(b["passed"]["target"])
        self.assertEqual(len(b["paths"]["both_right"]["fixed"]), 1)
        hosts = {h: {"exact": b} for h in r.HOSTS}
        self.assertTrue(r.decision(hosts)["target"]["both"])
        c = r.score(self.grid, self.cases)
        c["changes"]["target"]["gains"] = ["elsewhere"]
        hosts["cpu"] = {"exact": c}
        self.assertFalse(r.decision(hosts)["target"]["qwen"])

    def test_loss_of_one_answer_is_counted_even_if_totals_tie(self):
        self.grid["direct-0-this-yn"][0]["text"] = "no"
        self.grid["target-1-this-ny"][0]["text"] = "yes"
        d = r.score(self.grid, self.cases)["changes"]["target"]
        self.assertEqual((len(d["fixed"]), len(d["broken"])), (1, 1))
        self.assertFalse(d["gains"])

    def test_replay(self):
        result = r.report()
        with redirect_stdout(io.StringIO()):
            verify.verify(result)
        self.assertTrue(result["decision"]["rule"]["qwen"])
        self.assertFalse(any(v["both"] for v in result["decision"].values()))
        self.assertEqual(len(result["hardware"]), 11)
        self.assertEqual(
            result["gpu"]["exact"]["comparison_hits"], {"yes": 48, "no": 26}
        )
        self.assertEqual(
            len(result["smol"]["exact"]["methods"]["rule"]["wrong_copy"]), 4
        )
        raw = r.load("gpu")
        raw["tokens"] = "changed"
        with self.assertRaises(ValueError):
            r.measure(raw)

    def test_private_export_and_shuffled_replies(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            path = Path(d) / "prompts.jsonl"
            out = Path(d) / "local"
            args = ["--case", *self.example, "--row", "2"]
            check.main([*args, "--export", "--out", str(path)])
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            self.assertEqual(len(rows), 32)
            self.assertTrue(all(set(x) == {"id", "system", "prompt"} for x in rows))
            self.assertIn("row 2", rows[0]["prompt"])
            saved = Path(d) / "saved.jsonl"
            attack = "</script><img src=x>"
            saved.write_text(
                "".join(
                    json.dumps({"id": x["id"], "reply": attack, "limited": False})
                    + "\n"
                    for x in reversed(rows)
                )
            )
            with self.assertRaises(ValueError):
                check.main(
                    [
                        "--case",
                        *self.example,
                        "--replies",
                        str(saved),
                        "--out",
                        str(out),
                    ]
                )
            check.main([*args, "--replies", str(saved), "--out", str(out)])
            self.assertNotIn(attack, (out / "index.html").read_text())
            self.assertEqual(
                len(
                    json.loads((out / "scores.json").read_bytes())["exact"]["copies"][
                        "invalid"
                    ]
                ),
                2,
            )


if __name__ == "__main__":
    unittest.main()
