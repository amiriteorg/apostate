# SPDX-License-Identifier: AGPL-3.0-or-later
import re
import unittest

import style as s
import style_report as sr
from research.style.verify import verify
from test_style import sample


class Readers(unittest.TestCase):
    def test_post_hoc_rule(self):
        line = sr.answer_line("Answer: Willow\nSo, the answer is: **Birch**. ✅\nYes.")
        self.assertEqual(line["word"], "Birch")
        for text in (
            "It could be Willow.",
            "Answer: Willow or Birch",
            "Answer: [M] Willow",
        ):
            self.assertIsNone(sr.answer_line(text))

    def test_length(self):
        short = s.read(s.HERE / "gpu.json")
        long = s.read(s.HERE / "length.json")
        results = sr.inspect_length(long, short)
        self.assertTrue(results["prediction"])
        self.assertEqual(len(results["remaining"]), 15)
        self.assertEqual(results["remaining"], results["explicit_original"])
        self.assertFalse(
            s.judge(s.records()[0], long["arms"]["original"]["long"]["replies"][0])[
                "value"
            ]
        )
        self.assertTrue(results["lines"]["original"][1]["right"])
        self.assertEqual(sr.answer_line("**Final answer: XYZ**")["word"], "XYZ")

    def test_published_results(self):
        report = sr.comparison(*sr.published())
        self.assertEqual(report["advance"], {"bare": False, "cite": False})
        for h in ("cpu", "gpu"):
            scores = report[h]["scores"]
            self.assertEqual(len(scores["ask_bare"]["bare"]), 72)
            self.assertEqual(len(scores["bare"]["bare"]), 23)
            self.assertEqual(
                scores["bare"]["changes"]["retained"], {"gained": [91], "lost": [80]}
            )
            self.assertEqual(scores["cite"]["cite"], [16, 25])
            self.assertTrue(
                all(s.records()[n - 1]["tag"] is None for n in scores["cite"]["cite"])
            )
        self.assertEqual(
            report["length"]["scores"]["bare"]["caught_up"],
            [10, 11, 13, 19, 31, 33, 37, 40, 65, 69],
        )
        self.assertEqual(len(report["length"]["scores"]["cite"]["caught_up"]), 8)

    @unittest.skipUnless(__debug__, "The independent checker requires assertions")
    def test_reject_inflated_score(self):
        report = sr.comparison(*sr.published())
        self.assertEqual(verify(report), 15)
        report["cpu"]["scores"]["cite"]["cite"].append(31)
        with self.assertRaises(AssertionError):
            verify(report)

    def test_personal_receipts(self):
        data = s.read(s.HERE / "example.json")
        self.assertNotIn("##DATA##", sr.example())
        self.assertNotEqual(data["sha256"], s.read(s.HERE / "gpu.json")["sha256"])
        checks = set()
        for k in s.STYLES:
            receipt = s.read(s.HERE / (k + "-export.json"))
            manifest = receipt.pop("manifest")
            self.assertTrue(re.fullmatch(r"[a-f0-9]{64}", manifest))
            checks.add(manifest)
            self.assertEqual(
                receipt,
                {
                    "format": "apostate-preference-export/1",
                    "preference": k,
                    "sha256": data["sha256"],
                    "inputs": s.fingerprint(data["questions"]),
                    "questions": 4,
                    "session": s.fingerprint(data),
                },
            )
        self.assertEqual(len(checks), 2)

    def test_reader_without_followup(self):
        a, b = sample("gpu"), sample("cpu")
        a["arms"]["bare"]["replies"][5] = a["arms"]["reload_bare"]["replies"][5] = (
            "</script><img src=x>"
        )
        html = sr.page(a, b)
        self.assertNotIn("<img", html)
        self.assertNotIn("##DATA##", html)
        self.assertIn('"public":false', html)
        self.assertNotIn('"long":{', html)
        b["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "same saved edit"):
            sr.page(a, b)
