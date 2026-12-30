# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check evidence changes, controls and saved edit comparisons."""

import unittest
from copy import deepcopy
from itertools import product

import change_report as report
import change_study as study


def reply(text):
    return {"text": text, "limited": False}


def perfect(cases):
    return [
        [reply("A {} B {}".format(*report.target(c, k))) for k in study.ARMS]
        for c in cases
    ]


class Changes(unittest.TestCase):
    def setUp(self):
        self.cases = study.examples()
        self.rows = perfect(self.cases)

    def test_one_digit_and_balanced_keys(self):
        self.assertEqual(len({q for g in study.questions(self.cases) for q in g}), 144)
        for rule in study.numeric.BOUNDS:
            self.assertCountEqual(
                [
                    tuple(report.target(c, "start"))
                    for c in self.cases
                    if c["rule"] == rule
                ],
                list(product(("YES", "NO"), repeat=2)),
            )
        for c in self.cases:
            for j, (u, v, pos) in enumerate(study.EDGES):
                edits = [
                    (x, y)
                    for x, y in zip(
                        study.question(c, u), study.question(c, v), strict=True
                    )
                    if x != y
                ]
                self.assertEqual(
                    edits, [tuple(str(study.values(c, t)[pos]) for t in (u, v))]
                )
                diffs = [
                    n
                    for n, (x, y) in enumerate(
                        zip(report.target(c, u), report.target(c, v), strict=True)
                    )
                    if x != y
                ]
                self.assertEqual(diffs, [pos] if j < 4 else [])

    def test_validation(self):
        for key, val in (
            ("rule", "maybe"),
            ("limits", [3]),
            ("A", [5, 4, 8]),
            ("A", [5, 8, 2]),
            ("B", [True, 2, 6]),
            ("things", None),
        ):
            with self.assertRaises(ValueError):
                study.validate([{**self.cases[0], key: val}])

    def test_parser(self):
        self.assertEqual(report.parse(reply(" A YES  \nB NO ")), ["YES", "NO"])
        for text in (
            "A YES A NO",
            "A NO B YES.",
            "B YES A NO",
            "a YES b NO",
            "YES NO",
            "A NO B Y",
            "A YES B NO because",
        ):
            self.assertIsNone(report.parse(reply(text)))
        for extra in ({"limited": True}, {"status": "failed"}):
            self.assertIsNone(report.parse({**reply("A YES B NO"), **extra}))

    def test_shared_endpoints(self):
        before = report.score(self.cases, self.rows)
        self.assertEqual(
            [len(before[k]) for k in ("update", "control", "complete", "correct")],
            [96, 48, 24, 144],
        )
        self.rows[0][1] = reply("A YES B YES")
        after = report.score(self.cases, self.rows)
        self.assertEqual(after["drift"], ["1-1"])
        self.assertIn("1-1", after["moved_right"])
        self.assertEqual(
            report.compare(before, after)["update"]["lost"], ["1-1", "1-4"]
        )
        self.assertEqual(len(after["control"]), 48)
        self.rows[0][0]["limited"] = True
        a = report.score(self.cases, self.rows)
        self.assertEqual(a["unscored"], ["1-1", "1-3", "1-5", "1-6"])
        self.assertFalse(a["drift"])

    def test_no_credit_for_stable_errors(self):
        rows = [[reply("A YES B YES")] * 6] * 24
        out = report.score(self.cases, rows)
        self.assertFalse(out["update"] or out["complete"] or out["drift"])
        self.assertEqual(len(out["control"]), 12)

    def test_pass_requires_control_and_no_losses(self):
        before = deepcopy(self.rows)
        before[0][0] = reply("A YES B YES")
        a = report.score(self.cases, before)
        b = report.score(self.cases, self.rows)
        summary = {
            "original": a,
            "edited": b,
            "changes": report.compare(a, b),
            "witness": [reply("TRUE"), reply("FALSE")],
            "misses": [],
        }
        self.assertTrue(report.passes(summary))
        for field in (
            "control",
            "correct",
            "update",
            "invalid",
            "drift",
            "control_drift",
        ):
            broken = deepcopy(summary)
            broken["changes"][field][
                "lost" if field in ("correct", "control", "update") else "gained"
            ].append(1)
            self.assertFalse(report.passes(broken))
        self.assertFalse(report.passes({**summary, "misses": [1]}))
        summary["witness"][0]["limited"] = True
        self.assertFalse(report.passes(summary))
