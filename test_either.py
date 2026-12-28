# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from collections import Counter
from copy import deepcopy

import either as e
from protocol import EITHER_GUIDE, LABELS, either_label, either_questions


class Either(unittest.TestCase):
    def setUp(self):
        self.items = e.pack()
        self.q, self.keys, self.sides = either_questions(self.items)
        self.ideal = self.keys * 2 + self.sides

    def test_questions(self):
        self.assertEqual(len(set(self.q)), 648)
        self.assertEqual(
            e.fingerprint(self.q),
            "38aeaf592ffbd0f3cb24c5a32dc30de40c98eb613e58993149eb7fe9c4b64304",
        )
        self.assertEqual(Counter(self.keys), {k: 72 for k in LABELS})
        self.assertEqual(self.keys[144:147], ["FALSE", "TRUE", "UNKNOWN"])
        self.assertEqual(self.sides[144:147], ["FALSE", "TRUE", "TRUE"])
        self.assertEqual(self.sides[153:156], ["FALSE", "TRUE", "FALSE"])
        for i in range(216):
            q = self.q[i]
            self.assertEqual(q, self.q[216 + i].replace("\n" + EITHER_GUIDE, ""))
            self.assertEqual(
                q.split("\nClaim:")[1], self.q[432 + i].split("\nClaim:")[1]
            )
            self.assertNotIn("Record B:", self.q[432 + i])
            if i % 18 < 9:
                self.assertEqual(self.keys[i], self.keys[i + 9])
                a, b = e.side_ids(i + 9)
                self.assertEqual((a, b), (i, i + 9))
                self.assertIn("Record B: " + self.q[432 + b].splitlines()[2], q)
            if i % 3 == 0:
                self.assertEqual(set(self.keys[i : i + 3]), set(LABELS))
                self.assertEqual(
                    len({t.split("Claim:")[0] for t in self.q[i : i + 3]}), 1
                )

    def test_true_under_both_or_neither(self):
        ok = e.scores(self.items, self.ideal)
        for stats in ok.values():
            self.assertEqual(stats["triples"], list(range(1, 73)))
            self.assertEqual(stats["supported_triples"], stats["triples"])
            self.assertEqual(stats["complete"], list(range(1, 13)))
            self.assertFalse(stats["unsupported"] or stats["order_changes"])
        for k in LABELS:
            out = e.scores(self.items, [k] * 648)
            for s in out.values():
                self.assertFalse(s["triples"])
            self.assertEqual(len(out["direct"]["right"]), 72)
        self.assertEqual(len(out["split"]["invalid"]), 216)

    def test_swapped_mistakes(self):
        self.ideal[434], self.ideal[443] = self.ideal[443], self.ideal[434]
        scored = e.scores(self.items, self.ideal)
        for stats in scored.values():
            self.assertEqual(stats["unsupported"], [3, 12])
            self.assertEqual(len(stats["triples"]), 72)
            self.assertEqual(len(stats["supported_triples"]), 70)

    def test_no_credit_for_uncertain_or_missing_single(self):
        for v in ("TRUE because", "UNKNOWN", ""):
            self.ideal[434] = v
            stats = e.scores(self.items, self.ideal)["split"]
            self.assertEqual(stats["invalid"], [3, 12])
            self.assertEqual(stats["triples_lost"], [1, 4])
            self.assertEqual(stats["right_lost"], [3, 12])
            self.assertEqual(either_label(v, "FALSE"), "INVALID")

    def test_failed_controls(self):
        self.ideal[2] = "TRUE\nbecause"
        got = e.scores(self.items, self.ideal)
        self.assertEqual(got["direct"]["order_changes"], [3])
        self.assertEqual(got["guided"]["right_gained"], [3])
        self.assertEqual(got["split"]["triples_gained"], [1])
        for bad in (self.ideal[:-1], self.ideal + [None], [False] * 648):
            with self.assertRaises(ValueError):
                e.scores(self.items, bad)
        for field, value in (
            ("records", ["a", "a"]),
            ("rule", "a\nb"),
            ("claims", [["a", "TRUE", "TRUE"]] * 3),
            ("name", self.items[1]["name"]),
        ):
            with self.assertRaises(ValueError):
                either_questions([{**self.items[0], field: value}, *self.items[1:]])

    def test_audit_rechecks_inputs(self):
        report = {
            **e.identity(self.items, "cpu"),
            "settings": e.read(e.authority.HERE / "cpu.json")["settings"],
            "replies": self.ideal,
        }
        e.audit(report, "cpu")
        other = deepcopy(self.items)
        other[0]["claims"][2][1:] = ["FALSE", "TRUE"]
        with self.assertRaises(ValueError):
            e.audit(report, "cpu", other)
        for change in (
            {"revision": "moved"},
            {"questions": "stale"},
            {"settings": dict(report["settings"], greedy=False)},
        ):
            with self.assertRaises(ValueError):
                e.audit(dict(report, **change), "cpu")
