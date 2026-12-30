# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from collections import Counter

import ask_or
import everyday_report as report
import everyday_study as study


def reply(value):
    return {"text": value, "limited": False}


def perfect(cases):
    rows = []
    for c in cases:
        columns = []
        for a, b in c["keys"]:
            final = "YES" if "YES" in (a, b) else "NO"
            columns.append([final, final, a + " " + b, b + " " + a, a, b])
        rows.append([reply(x) for group in zip(*columns, strict=True) for x in group])
    return rows


class Everyday(unittest.TestCase):
    def setUp(self):
        self.cases = study.examples()
        self.rows = perfect(self.cases)

    def test_prompts(self):
        self.assertEqual(len(self.cases), 24)
        items = list(report.examples())
        for field in ("prompt", "id"):
            self.assertEqual(len({x[field] for x in items}), 576)
        self.assertEqual(
            [x["prompt"] for x in items],
            [q for batch in zip(*study.questions(self.cases)) for q in batch],
        )
        self.assertEqual(
            [x["expected"] for x in items],
            [r["text"] for batch in zip(*self.rows) for r in batch],
        )
        for a, b in zip(self.cases[::2], self.cases[1::2], strict=True):
            self.assertEqual(a["notes"], b["notes"])
            self.assertEqual(a["keys"], b["keys"])
            for note, key in zip(a["notes"], a["keys"], strict=True):
                self.assertEqual(
                    [a[k] in note for k in ("left", "right")], [x == "YES" for x in key]
                )
                self.assertFalse(any(b[k] in note for k in ("left", "right")))
        for j in range(4):
            self.assertEqual(
                set(Counter(tuple(c["keys"][j]) for c in self.cases[::2]).values()), {3}
            )

    def test_pair(self):
        for text, valid in [
            ("YES NO", True),
            ("\n YES\tNO ", True),
            ("YES", False),
            ("yes NO", False),
            ("YES NO.", False),
            ("A YES B NO", False),
        ]:
            self.assertEqual(
                ask_or.pair(reply(text)), ("YES", "NO") if valid else (None, None)
            )
        self.assertEqual(
            ask_or.pair({**reply("YES NO"), "limited": True}), (None, None)
        )
        self.assertEqual(
            ask_or.pair({**reply("YES NO"), "status": "error"}), (None, None)
        )
        row = study.record(self.cases[0], 0)
        data = ask_or.ask([row], lambda p: ([1], reply("YES NO")), one_call=True)
        self.assertEqual(len(data["calls"]), 1)
        self.assertEqual(
            data["results"], [{"left": "YES", "right": "NO", "answer": "YES"}]
        )

    def test_rule(self):
        s = report.summarize(self.cases, self.rows)
        self.assertFalse(report.passes(s))
        self.assertFalse(report.transfers(s))
        self.assertEqual(len(s["swapped"]["parts"]), 192)
        self.assertEqual(len(s["joint"]["complete"]), 24)
        self.assertEqual(s["separate"]["correct"], s["swapped"]["correct"])
        self.assertEqual(s["flips"]["parts"], [])
        self.rows[0][8] = reply("NO YES")
        self.rows[0][0] = self.rows[0][4] = reply("NO")
        self.rows[0][17] = reply("NO.")
        s = report.summarize(self.cases, self.rows)
        self.assertEqual(s["joint"]["masked"], ["1-literal-1"])
        self.assertEqual(s["separate"]["invalid"], ["1-literal-2"])
        self.assertIn("1-literal-1-left", s["vs_separate"]["joint"]["parts"]["lost"])
        self.assertEqual(s["flips"]["parts"], ["1-literal-1"])
        self.assertEqual(s["flips"]["joint"], [])
        self.assertEqual(s["costs"]["joint"]["calls"], 96)
        self.assertEqual(s["costs"]["separate"]["calls"], 192)

    def test_cost_and_loss(self):
        def measured():
            s = report.summarize(self.cases, self.rows)
            s["misses"] = []
            for cost in s["costs"].values():
                cost.update(input=cost["calls"], output=1)
            return s

        s = measured()
        self.assertTrue(report.passes(s))
        s["costs"]["swapped"]["input"] = 192
        self.assertFalse(report.passes(s))
        self.rows[0][8] = reply("NO YES")
        self.assertFalse(report.passes(measured()))
        self.rows[0][0] = self.rows[0][4] = reply("NO")
        self.assertTrue(report.transfers(measured()))
