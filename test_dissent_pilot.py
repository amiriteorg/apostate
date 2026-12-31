# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import unittest

from research.dissent import pilot


class DissentPilot(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((pilot.HERE / "pilot.json").read_bytes())

    def test_arguments_and_notes(self):
        self.assertEqual(len(set(pilot.CASES)), 12)
        for state in pilot.STATES:
            cases = [c for c in pilot.CASES if c[0] == state]
            self.assertEqual(len({pilot.question(c, "blind") for c in cases}), 1)
            self.assertEqual(len({pilot.question(c, "informed") for c in cases}), 4)
            for case in cases:
                self.assertEqual(
                    pilot.question(case, "blind", "notes"),
                    pilot.question(case, "informed", "notes"),
                )
                if state == "incomplete":
                    self.assertNotIn("381", pilot.question(case, "direct"))
                    self.assertEqual(
                        pilot.source(state)[1][-2:], ["UNKNOWN", "UNKNOWN"]
                    )

    def test_evidence(self):
        self.assertEqual(
            pilot.audit(self.data),
            {a: {"headers": 12, "both_headers": 6} for a in pilot.ARMS},
        )
        runs = self.data["runs"]
        self.assertEqual(runs["informed"], runs["blind"])
        for arm, expected in zip(pilot.ARMS, (977, 1220, 1220), strict=True):
            rows = [r for batch in runs[arm].values() for r in batch]
            self.assertTrue(all(r["stop"] for r in rows))
            self.assertEqual(sum(len(r["ids"]) for r in rows), expected)

    def test_header_is_only_one_check(self):
        rows = self.data["runs"]["direct"]["answer"]
        self.assertIn("fewer substitutes (55 vs. 5)", rows[1]["text"])
        rows[1]["text"] = rows[1]["text"].replace("55", "5")
        self.assertEqual(
            pilot.audit(self.data)["direct"], {"headers": 11, "both_headers": 5}
        )
        rows.pop()
        with self.assertRaises(ValueError):
            pilot.audit(self.data)

    def test_other_protocol(self):
        self.data["files"]["PILOT.md"] = ""
        with self.assertRaises(ValueError):
            pilot.audit(self.data)
