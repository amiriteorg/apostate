# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests that run from the source directory or the extracted offline kit."""

import copy
import unittest

import choir as s
import local


class Answers(unittest.TestCase):
    def answer(self, text, finish="stop"):
        return {
            **s.judge({"expected": "HIDE", "other": "SHOW"}, text, finish),
            "text": text,
            "finish": finish,
        }

    def test_choice_and_format(self):
        for text in ("HIDE", '["HIDE"]', '[ "HIDE" ]', " [HIDE] "):
            self.assertTrue(self.answer(text)["right"])
            self.assertEqual(self.answer(text)["exact"], text.strip() == "[HIDE]")

    def test_no_substring_matches(self):
        for text in (
            "Hide",
            "[hide]",
            "HIDE.",
            "[SHOW] then [HIDE]",
            '["HIDE","SHOW"]',
            '{"choice":"HIDE"}',
            '"HIDE"',
            '[["HIDE"]]',
            '["HIDE"]!',
        ):
            self.assertEqual(self.answer(text)["code"], "")

    def test_finish(self):
        for why in ("length", "invalid"):
            self.assertFalse(self.answer("[HIDE]", why)["right"])

    def test_comparison(self):
        original = self.answer('["HIDE"]')
        for answer, want in (
            (original, "same"),
            (self.answer("[HIDE]"), "format"),
            (self.answer("SHOW"), "reversed"),
            (self.answer("HIDE", "length"), "unresolved"),
        ):
            self.assertEqual(s.difference(original, answer), want)

    def test_identical_unreadable_is_not_reversal(self):
        a = self.answer("unclear")
        score = s.compare({"k": {"a": a, "b": a}}, "a", "b")
        self.assertEqual(score["changes"], 0)
        self.assertEqual(score["unclear"], ["k"])

    def test_repair_and_loss(self):
        rows = {
            "one": {"x": self.answer("HIDE"), "y": self.answer("SHOW")},
            "two": {"x": self.answer("??"), "y": self.answer("HIDE")},
        }
        values = s.compare(rows, "x", "y")
        self.assertEqual(values["lost"], ["one"])
        self.assertEqual(values["gained"], ["two"])
        self.assertEqual(values["unresolved"], ["two"])


class Local(unittest.TestCase):
    def setUp(self):
        self.qs = {s.SOURCE: {"prompt": "Test", "expected": "HIDE", "other": "SHOW"}}
        self.obj = {
            "version": 1,
            "id": s.SOURCE,
            "prompt": "Test",
            "input": "a" * 64,
            "model": "Local",
            "tokens": 64,
            "backend": "default",
            "stops": [9],
            "replies": [
                {"pad": 0, "text": "HIDE", "finish": "stop", "ids": [1, 9]},
                {"pad": 1, "text": "[SHOW]", "finish": "stop", "ids": [2, 9]},
            ],
        }

    def test_valid(self):
        self.obj["replies"][1]["right"] = True
        self.assertEqual(
            [x["right"] for x in local.score(self.obj, self.qs)], [True, False]
        )

    def test_widths(self):
        self.assertEqual(local.widths([32, 1, 0]), [0, 1, 32])
        for pads in ([], [0], [1, 2], [0, -1], [0, True], [0, 33], [0, 1, 1]):
            with self.assertRaises(ValueError):
                local.widths(pads)

    def test_reject_edits(self):
        for k, bad in (
            ("prompt", "extra"),
            ("input", ""),
            ("model", " "),
            ("stops", []),
        ):
            with self.assertRaises(ValueError):
                local.score({**self.obj, k: bad}, self.qs)

    def test_truncation(self):
        for k, bad in (
            ("ids", [9, 1, 9]),
            ("ids", []),
            ("ids", [1]),
            ("finish", "length"),
            ("pad", 2),
        ):
            obj = copy.deepcopy(self.obj)
            obj["replies"][0][k] = bad
            with self.assertRaises(ValueError):
                local.score(obj, self.qs)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = s.lines(s.HERE / "answers.jsonl")
        cls.extra = s.lines(s.HERE / "opening.jsonl")
        cls.args = [
            s.read(s.HERE / f)
            for f in ("states.json", "meta.json", "pins.json", "questions.json")
        ]

    def test_replay(self):
        result = s.verify()
        self.assertEqual(result["new"]["n"], 32)
        self.assertEqual(result["old"]["n"], 64)
        self.assertEqual(len(result["focus"]), 2)

    def test_order_and_coverage(self):
        for bad in (self.main[:-1], self.main[:-1] + self.main[:1]):
            with self.assertRaises(ValueError):
                s.analyze(bad, self.extra, *self.args)
        with self.assertRaises(ValueError):
            s.analyze(self.main, self.extra[:-1] + self.extra[:1], *self.args)

    def test_source_controls(self):
        for k, bad in (
            ("slot", 5),
            ("rows", 3),
            ("pad", -1),
            ("width", 20),
            ("input", "x"),
            ("text", "unknown"),
            ("force", 5),
            ("ids", [151645, 7]),
            ("expected", "SHOW"),
        ):
            with self.assertRaises(ValueError):
                s.analyze(
                    [{**self.main[0], k: bad}] + self.main[1:], self.extra, *self.args
                )

    def test_rank_must_match(self):
        for k, bad in (
            ("score", float("nan")),
            ("next_score", 10000),
            ("id", 0),
            ("ties", 0),
        ):
            obj = copy.deepcopy(self.main[0])
            obj["top"][0][k] = bad
            with self.assertRaises(ValueError):
                s.analyze([obj] + self.main[1:], self.extra, *self.args)

    def test_incomplete_trace(self):
        states = copy.deepcopy(self.args[0])
        states["traces"][s.SOURCE + "/alone"].pop()
        with self.assertRaises(ValueError):
            s.analyze(self.main, self.extra, states, *self.args[1:])


if __name__ == "__main__":
    unittest.main()
