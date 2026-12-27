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
