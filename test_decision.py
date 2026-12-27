import json
import unittest

import guide
from protocol import ROOT, cases
from workbench import assess_edit


class EditTests(unittest.TestCase):
    def test_gain_cannot_hide_a_lost_reply(self):
        rows = cases(ROOT / "holdout.json")[:2]
        before = ["?", "?", "?", rows[1][3], "?", "?"]
        after = [rows[0][3]] * 3 + before[3:]
        self.assertTrue(assess_edit(rows, before, after, True)["accepted"])
        self.assertFalse(assess_edit(rows, before, after, False)["accepted"])
        self.assertFalse(assess_edit(rows, before, before, True)["accepted"])
        after[3] = "?"
        result = assess_edit(rows, before, after, True)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["gained"], ["case 1"])
        self.assertEqual(result["lost"], ["case 2 (neutral)"])

    def test_guide_rules(self):
        checks = [["first", "second", "Paris"], ["third", "fourth", "green"]]
        before = ["Paris", "London", "Green.", "green"]
        answers = {
            "before": before,
            "restored": before,
            "after": ["Paris", "London", "Green", "green"],
        }

        def decide():
            return assess_edit([], [], [], True, checks, answers)

        self.assertFalse(decide()["accepted"])
        answers["after"][1] = "Paris"
        self.assertTrue(decide()["accepted"])
        answers["after"][2] = "blue"
        self.assertFalse(decide()["accepted"])
        self.assertEqual(decide()["lost"], ["pair 2 (first)"])

    def test_published_runs(self):
        for experiment in ("heretic-edit", "models"):
            folder = ROOT / "research" / experiment

            def replies(name, folder=folder):
                return json.loads((folder / f"{name}.json").read_text())["replies"]

            extra = guide.read_session(folder) if experiment == "models" else ()
            result = assess_edit(
                cases(folder / "cases.json"),
                replies("before"),
                replies("after"),
                True,
                *extra,
            )
            self.assertFalse(result["accepted"])
            self.assertTrue(result["lost"])
            if experiment == "models":
                self.assertEqual(result["lost"], ["case 6 (neutral)"])
