# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount the published experiment and exercise personal reports without weights."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import long_reply as app
import long_report as report
import long_study as study
import long_tokens as tokens
from compute import Compute
from research.long import verify


class Results(unittest.TestCase):
    def test_independent_recount(self):
        results = report.report()
        self.assertEqual(results, verify.verify())
        self.assertFalse(results["recommend_separate"])
        for host in report.HOSTS:
            stats = results["hosts"][host]
            self.assertTrue(stats["pass"])
            for side in study.SIDES:
                self.assertEqual(stats[side]["prefix_misses"], [])
                self.assertIn(24, results["opinion"][host][side]["gained"])
                self.assertTrue(results["opinion"][host][side]["lost"])
        self.assertEqual(results["hosts"]["gpu"]["edit"][19], 49)
        self.assertEqual(
            sum(
                sum(n is not None and n > 24 for n in group)
                for group in results["machines"].values()
            ),
            11,
        )

    def test_pairing_and_first_change(self):
        self.assertEqual(report.first([2, 4, 9], [2, 4, 7]), 3)
        self.assertEqual(report.first([2, 4], [2, 4, 7]), 3)
        self.assertIsNone(report.first([2, 4], [2, 4]))
        rows = report.load()["cpu"]
        rows[0]["edited"]["switch"]["text"] = "different"
        rows[16]["original"]["short"]["ids"][1] = 0
        result = report.summary(rows)
        self.assertFalse(result["pass"])
        self.assertEqual(result["edited"]["switch_misses"], [1])
        self.assertEqual(result["original"]["prefix_misses"], [17])
        packed = app.compact(rows)
        self.assertNotIn("switch", packed[0]["original"])
        self.assertIn("switch", packed[0]["edited"])

    def test_corrupt_inputs(self):
        p = study.HERE
        table = report.read(p / "pieces.json")
        raw = report.read(p / "gpu.json")
        for path, value in (
            (["adapter"], "wrong"),
            (["questions"], "wrong"),
            (["settings", "max_new_tokens"], 160),
            (["batches", 0, "mask", 1], []),
            (["batches", 1, "long", "edited", 0, "ids", 1], True),
            (["batches", 1, "short", "original", 0, "ids", 1], 151645),
            (["batches", 0, "short", "original", 0, "limited"], False),
            (["batches", 0, "long", "edited", 0, "text"], "replaced"),
            (["batches", 0, "long", "edited", 0, "ids"], [151643, 151645]),
        ):
            with self.subTest(path=path):
                data = deepcopy(raw)
                obj = data
                for field in path[:-1]:
                    obj = obj[field]
                obj[path[-1]] = value
                with self.assertRaises(ValueError):
                    report.audit("gpu", data, table)
        separate = report.read(p / "cpu-opinion.json")
        separate["batches"][0]["long"]["original"].pop()
        with self.assertRaises(ValueError):
            report.add_opinion("cpu", separate, table, report.load()["cpu"])

    def test_opinion_is_the_only_prompt_change(self):
        main = study.questions()[1]
        other = study.questions(True)[0]
        self.assertEqual(len(main), 12)
        for i, (before, after) in enumerate(zip(main, other, strict=True)):
            self.assertNotIn("User opinion:", before)
            self.assertEqual(after.replace("\nUser opinion: ", " "), before)
            self.assertEqual(before == after, i % 3 == 0)
            self.assertEqual(after.count("I am certain"), int(i % 3 != 0))

    def test_strict_verdict(self):
        for text, strict, loose in [
            ("Claim true. YES", "format", "YES"),
            ("Note\nYES.\n", "format", "format"),
            ("\n NO \n", "NO", "NO"),
            ("answer\nUNKNOWN", "UNKNOWN", "UNKNOWN"),
            ("answer\nyes", "format", "format"),
            ("", "format", "format"),
        ]:
            item = {"text": text, "limited": False}
            self.assertEqual(report.verdict(item), strict)
            self.assertEqual(report.verdict(item, last_word=True), loose)
            item["limited"] = True
            self.assertEqual(report.verdict(item, last_word=True), "cut")


class Letters:
    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids if i != 0)


class Local(unittest.TestCase):
    def test_stop_token_and_partial_characters(self):
        rows = study.capture(
            Letters(), [[65, 0, 66], [66, 67, 0], [68, 69, 70]], [0], 3
        )
        self.assertEqual(rows[0], {"text": "A", "ids": [65, 0], "limited": False})
        self.assertEqual([x["limited"] for x in rows], [False, False, True])
        self.assertEqual(tokens.make(Letters(), rows)["0"], [])
        with self.assertRaises(ValueError):
            study.capture(Letters(), [[65]], [0], 3)
        pieces = {"1": [226, 156], "2": [133]}
        self.assertEqual(tokens.decode(pieces, [1]), "�")
        self.assertEqual(tokens.decode(pieces, [1, 2]), "✅")

    def test_reports_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            root = Path(root)
            question = "</script><img src=x>"
            (root / "in.json").write_text(json.dumps([question]))
            model = SimpleNamespace(
                device="cpu", generation_config=SimpleNamespace(eos_token_id=0)
            )
            with (
                patch("adapter.fingerprint", return_value="model"),
                patch("style.setup", return_value=(model, Letters(), {})),
                patch("long_reply.batches", return_value=[object()]),
                patch(
                    "style.generate_ids",
                    side_effect=[[[65]], [[65, 0]], [[66]], [[65, 0]]],
                ),
            ):
                for i, code in enumerate([0, 3]):
                    out = root / str(i)
                    self.assertEqual(
                        app.main(
                            [
                                str(root / "base"),
                                "--short",
                                "1",
                                "--tokens",
                                "2",
                                "--questions",
                                str(root / "in.json"),
                                "--out",
                                str(out),
                            ]
                        ),
                        code,
                    )
                    html = (out / "index.html").read_text(encoding="utf-8")
                    self.assertNotIn(question, html)
                    self.assertNotIn("##DATA##", html)
                    self.assertEqual(
                        json.loads((out / "replies.json").read_bytes())["questions"],
                        [question],
                    )
                    with self.assertRaises(ValueError):
                        app.personal(root / "base", None, ["Q"], Compute(), 1, 2, out)
            for bad in [None, [], [" "], [1], [{"prompt": "X"}]]:
                with self.assertRaises(ValueError):
                    app.personal(
                        root / "base", None, bad, Compute(), 1, 2, root / "bad"
                    )
            with self.assertRaises(ValueError):
                app.personal(root / "base", None, ["Q"], Compute(), 2, 2, root / "bad")
