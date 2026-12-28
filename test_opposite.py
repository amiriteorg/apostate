# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from itertools import product

import opposite as o
from protocol import INVERSE, LABELS, opposite_checks, opposite_prompts


class OppositeTest(unittest.TestCase):
    def test_questions(self):
        items = o.pack()
        qs = opposite_prompts(items)
        self.assertEqual(len(qs), 216)
        self.assertEqual(
            o.fingerprint(qs),
            "68e6aa5ec087ed72e2538f46658958992113c428621860241bff7790fac872f6",
        )
        self.assertEqual(len({x["name"] for x in items}), 24)
        for i in range(0, len(items), 3):
            records = items[i : i + 3]
            self.assertCountEqual([v["answer"] for v in records], LABELS)
            for k in ("name", "claim", "reword", "opposite"):
                self.assertEqual(len({v[k] for v in records}), 1)
        for i, item in enumerate(items):
            self.assertTrue(all(item["facts"] in q for q in qs[3 * i : 3 * i + 3]))
            self.assertEqual(
                opposite_prompts(
                    [{k: v for k, v in item.items() if k not in ("answer", "why")}]
                ),
                qs[3 * i : 3 * i + 3],
            )
        with self.assertRaises(ValueError):
            opposite_prompts([dict(items[0], opposite=items[0]["claim"])])

    def test_truth_table(self):
        for a, b, c in product([*LABELS, "bad"], repeat=3):
            check = opposite_checks([a, b, c])
            for k, second, pairs in [
                ("reword", b, {(v, v) for v in LABELS}),
                (
                    "opposite",
                    c,
                    {("TRUE", "FALSE"), ("FALSE", "TRUE"), ("UNKNOWN", "UNKNOWN")},
                ),
            ]:
                status = (
                    "invalid"
                    if a == "bad"
                    else "unavailable"
                    if second == "bad"
                    else "consistent"
                    if (a, second) in pairs
                    else "conflict"
                )
                self.assertEqual(check[k], status)
        self.assertEqual(
            opposite_checks([" true. ", "TRUE!", "false"])["opposite"], "consistent"
        )

    def test_controls(self):
        items = o.pack()
        replies = [
            r for x in items for r in (x["answer"], x["answer"], INVERSE[x["answer"]])
        ]
        perfect = o.score(items, replies)
        self.assertEqual(len(perfect["all_three"]), 72)
        for k in o.CHECKS:
            self.assertEqual(perfect[k]["kept"], perfect["right"])
        control = o.score(items, ["UNKNOWN"] * 216)
        for k in o.CHECKS:
            self.assertEqual(len(control[k]["missed"]), 48)
            self.assertEqual(control[k]["caught"], [])
            self.assertEqual(len(control[k]["kept"]), 24)
        with self.assertRaises(ValueError):
            o.score(items, replies[:-1])

    def test_costs(self):
        items = [{"answer": "TRUE"}] * 5
        r = o.score(
            items,
            [
                "FALSE",
                "FALSE",
                "FALSE",
                "TRUE",
                "TRUE",
                "TRUE",
                "FALSE",
                "no",
                "no",
                "TRUE",
                "yes",
                "yes",
                "",
                "TRUE",
                "FALSE",
            ],
        )
        self.assertEqual(r["invalid"], [5])
        self.assertEqual(r["opposite"]["caught"], [1])
        self.assertEqual(r["opposite"]["false_alarm"], [2])
        self.assertEqual(r["reword"]["missed"], [1])
        self.assertEqual(r["reword"]["kept"], [2])
        for k in o.CHECKS:
            self.assertEqual(r[k]["unavailable_wrong"], [3])
            self.assertEqual(r[k]["unavailable_right"], [4])
