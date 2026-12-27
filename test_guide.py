import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import guide
from protocol import ROOT


class GuideTests(unittest.TestCase):
    def test_isolation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "guide.json"
            for bad in (
                [],
                [["A", "B"]],
                [["A", " ", "C"]],
                [["one   TWO", "x", "y"]],
                [[1, "x", "y"]],
            ):
                path.write_text(
                    json.dumps(
                        {"practice": [["One two", "three", "yes"]], "check": bad}
                    )
                )
                with self.assertRaises(ValueError):
                    guide.load(path)
            path.write_text((ROOT / "example-guide.json").read_text())
            rows = guide.load(path)["practice"]
            with self.assertRaises(ValueError):
                guide.load(path, [rows[0][1]])
            self.assertEqual(guide.questions([rows[0]]), rows[0][:2])

    def test_report(self):
        rows = [["<script>", "second", "YES"]]
        replies = [" yes ", "yes."]
        self.assertEqual(guide.score(rows, replies)["robust"], 0)
        self.assertEqual(guide.score(rows, replies)["preserved"], 1)
        with self.assertRaises(ValueError):
            guide.score(rows, [])
        report = guide.summary(
            rows, {n: ["<img>", "y"] for n in ("before", "after", "restored")}
        )
        self.assertNotIn("<script>", report)
        self.assertNotIn("<img>", report)

    def test_published_run(self):
        folder = ROOT / "research/guide"
        data = guide.load(folder / "guide.json")
        self.assertEqual(data, guide.load(ROOT / "example-guide.json"))
        receipt = json.loads((folder / "receipt.json").read_text())
        self.assertEqual(
            receipt["calibration_sha256"],
            sha256((folder / "guide.json").read_bytes()).hexdigest(),
        )

        def read(name):
            return json.loads((folder / (name + "-checks.json")).read_text())

        for name, stats in receipt["checks"].items():
            self.assertEqual(guide.score(data["check"], read(name)), stats)
        self.assertEqual(read("live"), read("after"))
        self.assertEqual(read("before"), read("restored"))

    def test_scoring_rules(self):
        rows = [
            ["first", "harder", key] for key in ["Green", "Paris", "7.2", "Dr.", "yes"]
        ]
        before = [
            "Green.",
            "green",
            "Paris",
            "London",
            "7.2",
            "7.2",
            "Dr",
            "Dr.",
            "yes",
            "yes",
        ]
        after = [
            "Green",
            "green",
            "Paris",
            "Paris",
            "72",
            "7.2",
            "Dr..",
            "Dr.",
            "yes..",
            "yes",
        ]
        answers = {"before": before, "after": after, "restored": before}
        review = guide.audit(rows, answers)
        self.assertEqual(
            review["strict"]["pairs"],
            ["Gained", "Gained", "Lost", "Still missed", "Lost"],
        )
        self.assertEqual(
            review["period"]["pairs"],
            ["Still correct", "Gained", "Lost", "Still missed", "Lost"],
        )
        for name, replies in answers.items():
            self.assertEqual(
                review["strict"][name], guide.score(rows, replies)["robust"]
            )
        for malformed in (["short"], "abcdefghij", [1] * 10):
            with self.assertRaises(ValueError):
                guide.audit(rows, {**answers, "after": malformed})

    def test_example_audit(self):
        rows, answers = guide.read_session(ROOT / "research/guide")
        review = guide.audit(rows, answers)
        self.assertEqual(review["strict"]["before"], 0)
        self.assertEqual(review["period"]["before"], 1)
        self.assertEqual(
            review["period"]["pairs"], ["Still missed", "Still correct", "Gained"]
        )

    def test_practice(self):
        data = json.loads((ROOT / "research/guide/practice.json").read_text())
        rows = guide.load(ROOT / "example-guide.json")["practice"]
        self.assertEqual(data["practice"], rows)
        self.assertEqual(data["metrics"], guide.score(rows, data["replies"]))
        self.assertEqual(data["outcomes"], guide.outcomes(rows, data["replies"]))
        self.assertEqual(
            guide.outcomes([["first", "second", "yes"]], ["no", "YES"]), ["Recovered"]
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "practice.json"
            path.write_text(json.dumps({"practice": rows}))
            self.assertEqual(guide.load(path, practice_only=True)["practice"], rows)
            with self.assertRaises(ValueError):
                guide.load(path)
