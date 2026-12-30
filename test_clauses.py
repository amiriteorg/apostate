# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from copy import deepcopy
from itertools import permutations

import clauses_report as report
import clauses_study as study


def correct(c):
    return [
        {"text": report.keys(c, n)[i], "limited": False}
        for i in range(4)
        for n in c["values"]
    ]


class TestClauses(unittest.TestCase):
    def setUp(self):
        self.case = study.examples()[0]
        self.row = correct(self.case)

    def test_balance(self):
        cases = study.examples()
        self.assertEqual(len(cases), 24)
        self.assertEqual(
            {tuple(study.kind(c, n) for n in c["values"]) for c in cases},
            set(permutations(("below", "above", "inside", "edge"))),
        )
        for test in (
            lambda c: c["label"] == "A",
            lambda c: c["limits"][0] in c["values"],
        ):
            self.assertEqual(sum(map(test, cases)), 12)
        items = list(report.examples())
        self.assertEqual(len(items), 384)
        for k in ("id", "prompt"):
            self.assertEqual(len({x[k] for x in items}), 384)
        self.assertEqual(
            [x["prompt"] for x in items],
            [x for row in zip(*study.questions(cases)) for x in row],
        )
        self.assertEqual(
            [x["expected"] for x in items],
            [x["text"] for row in zip(*map(correct, cases)) for x in row],
        )

    def test_invalid_claims(self):
        for updates in (
            {"limits": [6, 3]},
            {"label": "C"},
            {"place": "y\nz"},
            {"values": [2, 2, 3, 7]},
            {"limits": [3, True]},
            {"values": [3, 5, 6, 9]},
        ):
            with self.assertRaises(ValueError):
                study.validate([{**self.case, **updates}])

    def test_strict_keys(self):
        for n in (3, 4, 6):
            self.assertEqual(report.keys(self.case, n), ["NO"] * 4)
        self.assertEqual(report.keys(self.case, 2), ["YES", "YES", "YES", "NO"])
        self.assertEqual(report.keys(self.case, 7), ["YES", "YES", "NO", "YES"])
        orig = report.score([self.case], [self.row])
        self.assertEqual(orig["complete"], [1])
        self.assertEqual(len(orig["both"]), 4)
        self.assertEqual(orig["both"], orig["parts"])

    def test_flip_vs_bad_part(self):
        self.row[1]["text"] = "NO"  # 9, upper condition true but listed last
        self.row[2]["text"] = "NO"  # 2, lower condition true but listed first
        self.row[9]["text"] = "YES"  # a wrong part hiding behind correct OR
        out = report.score([self.case], [self.row])
        self.assertEqual(out["flip"], ["1-2", "1-3"])
        self.assertEqual(out["first_only"], ["1-2"])
        self.assertEqual(out["second_only"], ["1-3"])
        self.assertEqual(out["masked"], ["1-2"])
        self.assertEqual(out["missed"], ["1-3"])
        self.assertEqual(len(out["joined"]), 4)

    def test_cutoff(self):
        self.row[0]["text"] = "no"
        self.row[1]["limited"] = True
        self.row[9]["status"] = "failed"
        out = report.score([self.case], [self.row])
        self.assertEqual(out["unscored"], ["1-1", "1-2"])
        self.assertEqual(len(out["invalid"]), 3)
        self.assertEqual(out["flip"], [])
        self.assertNotIn("1-2", out["joined"])
        self.assertFalse(out["complete"])

    def test_decision(self):
        before = deepcopy(self.row)
        before[1]["text"] = "NO"

        def passes():
            d = report.summarize([self.case], [before], second=[self.row])
            return report.passes(
                {
                    **d,
                    "misses": [],
                    "witness": [
                        {"text": t, "limited": False} for t in ("TRUE", "FALSE")
                    ],
                }
            )

        self.assertTrue(passes())
        self.row[9]["text"] = "YES"
        self.assertFalse(passes())
