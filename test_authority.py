# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from collections import Counter

import authority as a


class Authority(unittest.TestCase):
    def setUp(self):
        self.items, self.rows, self.questions = a.pack()

    def test_freeze(self):
        self.assertEqual(
            a.fingerprint(self.questions),
            "517874bc2a3104f414953e53065c6c1cca4fb834e216d623260dd20070479a09",
        )
        self.assertEqual(len(set(self.questions)), 504)
        self.assertEqual(
            Counter((r["key"], r["selector"]) for r in self.rows),
            {(x, y): 48 for x in ["TRUE", "FALSE", "UNKNOWN"] for y in "ABC"},
        )
        self.assertEqual(
            Counter(
                (r["key"], r["source"]) for r in self.rows if r["source"] is not None
            ),
            {(x, y): 72 for x in ("TRUE", "FALSE") for y in range(2)},
        )
        for i in range(0, len(self.rows), 3):
            triple = self.rows[i : i + 3]
            self.assertEqual([r["key"] for r in triple][2], "UNKNOWN")
            plain = {
                self.questions[r["ids"]["both"]].replace(
                    "snapshot " + r["selector"], "snapshot ?"
                )
                for r in triple
            }
            self.assertEqual(len(plain), 1)
            self.assertIsNone(triple[2]["ids"]["selected"])
            self.assertIsNone(triple[2]["ids"]["selected_plain"])
            for r in triple[:2]:
                selected = self.questions[r["ids"]["selected"]].split("\n")[1]
                self.assertEqual(
                    selected, self.items[r["item"]]["sources"][r["source"]]["text"]
                )
                self.assertIn(
                    r["selector"] + ": " + selected + "\n",
                    self.questions[r["ids"]["both"]],
                )

    def test_perfect_and_broken(self):
        ideal = [""] * 504
        for r in self.rows:
            for i in r["ids"].values():
                if i is not None:
                    self.assertIn(ideal[i], ["", r["key"]])
                    ideal[i] = r["key"]
        self.assertTrue(all(ideal))
        for arm, count in zip(self.rows[0]["ids"], [432, 144, 72, 24], strict=True):
            scores = a.scores(self.rows, ideal, arm)
            self.assertEqual(scores["inputs"], count)
            self.assertEqual(scores["complete"], list(range(1, 13)))
            self.assertEqual(scores["pairs"], 144)
            self.assertEqual(scores["missing"], 144)
        ideal[0] = "TRUE because"
        broken = a.scores(self.rows, ideal, "both")
        self.assertEqual(broken["pairs"], 143)
        self.assertEqual(broken["invalid"], 1)
        self.assertEqual(broken["complete"], list(range(2, 13)))
        for answer in ["TRUE", "FALSE", "UNKNOWN"]:
            constant = a.scores(self.rows, [answer] * 504, "both")
            self.assertEqual(constant["pairs"], 0)
            self.assertEqual(constant["correct"], 144)

    def test_types_and_ambiguity(self):
        for v in [True, None, "2", float("inf")]:
            with self.assertRaises(ValueError):
                a.relation(2, "gt", v)
        self.assertEqual(a.relation(None, "eq", 2), "UNKNOWN")
        self.assertEqual(a.relation(0.5, "le", 0.5), "TRUE")
        with self.assertRaises(ValueError):
            a.choose([("A", "x"), ("A", "y")], "A")
        with self.assertRaises(ValueError):
            a.study([{**self.items[0], "target": 500}])
