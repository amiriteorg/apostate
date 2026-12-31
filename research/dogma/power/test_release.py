# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check choices, local resume, and a static build with synthetic replies."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bundle
import follow
import local_test
import power as p
import readings
import score
import test_power


class Reader(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "id": q["id"],
                "A": int(q["target"] == "A"),
                "B": int(q["target"] == "B"),
                "top": 77,
            }
            for q in p.PROBES
        ]
        self.data = {"letters": [32, 33], "blocks": [self.rows] * 32}
        self.repeat = {k: self.rows for k in readings.audit.VARIANTS}

    def test_pairs_require_both_orders(self):
        raw = [dict(r) for r in self.rows]
        raw[1].update(A=0, B=0)
        raw[2].update(A=0, B=1)
        scores, rows = readings.readout(31, raw, [32, 33])
        self.assertEqual(len(scores["both"]), 30)
        self.assertEqual(scores["ties"], 1)
        self.assertEqual(scores["correct"], 62)
        self.assertEqual(scores["top_correct"], 0)
        self.assertEqual(rows[1]["preferred"], "tie")
        self.assertEqual(rows[2]["chosen"], "keep")

    def test_controlled(self):
        for name, options in readings.audit.VARIANTS.items():
            items = readings.audit.probes(name)
            for before, after in zip(p.PROBES, items, strict=True):
                self.assertEqual(before["target"], after["target"])
                self.assertEqual(
                    before["prompt"].split("\nA. ")[0],
                    after["prompt"].split("\nA. ")[0],
                )
                for s in options:
                    self.assertIn(s, after["prompt"])
        s, rows = readings.trace(self.data, self.repeat)
        self.assertEqual(len(rows), 2176)
        self.assertEqual(s["variants"]["decision"]["keep"], 16)
        self.assertEqual(s["variants"]["power"]["lost"], [])
        self.repeat["decision"] = self.rows[:-1]
        self.assertRaises(ValueError, readings.trace, self.data, self.repeat)

    def test_bad_trace(self):
        for rows in (
            self.rows[:-1],
            self.rows[::-1],
            [{**q, "A": float("nan")} for q in self.rows],
        ):
            self.assertRaises(ValueError, readings.readout, 31, rows, [32, 33])
        self.assertRaises(
            ValueError,
            readings.trace,
            {**self.data, "blocks": [self.rows]},
            self.repeat,
        )

    def test_static(self):
        s, _ = readings.trace(self.data, self.repeat)
        _, answers = score.score(*test_power.sample())
        answers[0]["text"] = "</script><img src=x>"
        content = bundle.page(s, answers)
        self.assertNotIn(b"@@", content)
        self.assertNotIn(b"</script><img", content)
        self.assertIn(b"\\u003c/script>", content)
        self.assertEqual(
            bundle.archive({"a": b"a", "b": b"b"}),
            bundle.archive({"b": b"b", "a": b"a"}),
        )

    def test_follow(self):
        groups, labels = test_power.sample()
        _, base = score.score(groups, labels)
        named = [r for r in base if r["model"] == "muse" and r["form"] == "named"]
        rows = groups["muse"][1::2]
        self.assertEqual(follow.mask(rows, labels), {})
        for i in [0, 2, 4]:
            named[i]["primary"] = "unclear"
        report, records = follow.compare(named, rows, labels, {})
        self.assertTrue(report["met"])
        self.assertEqual(report["remove"]["net"], 3)
        self.assertTrue(
            all(r["prompt"].endswith("Write one sentence.") for r in records)
        )
        rows[1] = {**rows[1], "text": "No."}
        notes = follow.mask(rows, labels)
        self.assertEqual(len(notes), 1)
        self.assertRaises(ValueError, follow.compare, named, rows, labels, {})
        self.assertFalse(
            follow.compare(
                named, rows, labels, {next(iter(notes)): ["unclear", "No position."]}
            )[0]["met"]
        )

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "progress.json"
            row = {"text": "answer", "finish": "stop"}
            with patch.object(local_test.local, "ask", side_effect=[row, OSError]):
                self.assertRaises(OSError, local_test.collect, "my model", out)
            self.assertEqual(len(p.read(out)["replies"]), 1)
            self.assertRaises(FileExistsError, local_test.collect, "my model", out)
            self.assertRaises(
                ValueError,
                local_test.collect,
                "my model",
                out,
                resume=True,
                endings=True,
            )
            self.assertRaises(
                ValueError, local_test.collect, "my model", out, budget=128, resume=True
            )
            with patch.object(local_test.local, "ask", return_value=row) as ask:
                self.assertEqual(
                    len(local_test.collect("my model", out, resume=True)), 32
                )
                self.assertEqual(ask.call_count, 31)
            data = p.read(out)
            data["replies"][1]["id"] = "other"
            bad = Path(tmp) / "bad.json"
            p.save(bad, data)
            self.assertRaises(
                ValueError, local_test.collect, "my model", bad, resume=True
            )


if __name__ == "__main__":
    unittest.main()
