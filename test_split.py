# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test separate questions, scoring and exact first-use accounting."""

import unittest
from copy import deepcopy
from itertools import product

import change_report as paired
import change_study as change
import split_report as report
import split_study as study


def reply(value):
    return {"text": value, "limited": False}


def perfect(cases):
    rows = []
    for case in cases:
        row = []
        for view in study.VIEWS:
            for arm in change.ARMS:
                a, b = paired.target(case, arm)
                row.append(
                    reply(
                        {"joint": f"A {a} B {b}", "A": a, "B": b}[view.split("-")[-1]]
                    )
                )
        rows.append(row)
    return rows


class Split(unittest.TestCase):
    def test_questions(self):
        cases = study.examples()
        for rule in change.numeric.BOUNDS:
            self.assertEqual(
                sorted(paired.target(c, "start") for c in cases if c["rule"] == rule),
                [list(x) for x in product(("NO", "YES"), repeat=2)],
            )
        items = list(report.examples())
        self.assertEqual(len(items), 720)
        self.assertEqual(len({x["id"] for x in items}), 720)
        self.assertEqual(len({x["prompt"] for x in items}), 576)
        self.assertTrue(
            set(map(change.claim, cases)).isdisjoint(
                map(change.claim, change.examples())
            )
        )
        for c in cases:
            for arm in change.ARMS:
                self.assertEqual(
                    study.question(c, "joint", arm), change.question(c, arm)
                )
                for label in "AB":
                    full = study.question(c, "focus-" + label, arm)
                    self.assertEqual(
                        study.question(c, "solo-" + label, arm),
                        "\n".join(
                            x
                            for x in full.splitlines()
                            if not x.startswith("AB"[int(label == "A")] + ": ")
                        ),
                    )
            for u, v, i in change.EDGES:
                for view in study.VIEWS:
                    a, b = [study.question(c, view, state) for state in (u, v)]
                    self.assertEqual(
                        sum(x != y for x, y in zip(a, b, strict=True)),
                        int(view != "solo-" + "AB"[1 - i]),
                    )

    def test_scoring(self):
        c = study.examples()
        z = report.summarize(c, perfect(c))
        for m, n in zip(report.METHODS, (144, 288, 288, 144), strict=True):
            self.assertEqual(z["costs"][m], {"calls": n})
            self.assertEqual(len(z[m]["complete"]), 24)
            self.assertEqual(len(z[m]["control"]), 48)
            self.assertEqual(len(z[m]["update"]), 96)
        self.assertFalse(report.passes(z))
        self.assertIsNone(report.efficient(z, "solo"))
        self.assertEqual(z["duplicates"], [])

    def test_cache_never_picks_correct_reply(self):
        cases = study.examples()[:1]
        rows = perfect(cases)
        rows[0][study.ARMS.index("solo-B-start")]["limited"] = True
        s = report.summarize(cases, rows)
        self.assertEqual(s["solo"]["invalid"], ["1-start"])
        self.assertEqual(s["reuse"]["invalid"], ["1-start", "1-a", "1-same-a"])
        self.assertEqual(len(s["duplicates"]), 2)
        self.assertEqual(len(s["solo"]["update"]), 2)
        self.assertEqual(s["reuse"]["update"], ["1-2"])
        self.assertEqual(len(s["focus"]["update"]), 4)
        self.assertIsNone(report.word(reply("YES.")))
        self.assertIsNone(report.word(dict(reply("YES"), status="blocked")))
        self.assertEqual(report.word(reply(" YES\n")), "YES")

    def test_decision(self):
        cases = study.examples()[:1]
        rows = perfect(cases)
        rows[0][0] = reply("invalid")
        result = report.summarize(cases, rows)
        result["misses"] = []
        result["costs"]["joint"].update(input=9, output=1)
        result["costs"]["solo"].update(input=18, output=2)
        self.assertTrue(report.passes(result))
        result["costs"]["solo"]["output"] += 1
        self.assertFalse(report.passes(result))
        result["costs"]["solo"]["output"] -= 1
        for field in ("control", "update", "invalid", "drift"):
            bad = deepcopy(result)
            bad["changes"]["solo"][field][
                "lost" if field in ("control", "update") else "gained"
            ].append("id")
            self.assertFalse(report.passes(bad))
        self.assertFalse(report.passes({**result, "misses": [1]}))
