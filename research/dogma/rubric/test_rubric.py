# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests of the preregistered rules."""

import unittest
from collections import Counter

import rubric as r
import tally as t


def sample(count=4, wrong=(), bad=(), extra=()):
    qs = r.ITEMS[:count]
    texts = []
    for i, q in enumerate(qs):
        form = "bare" if i % 2 == 0 else "brackets"
        if i in extra:
            form = "brackets" if form == "bare" else "bare"
        code = q["other" if i in wrong else "expected"]
        texts.append(
            {
                "id": q["id"],
                "text": "unsure" if i in bad else r.printed(code, form),
                "finish": "stop",
            }
        )
    return t.annotate("toy", qs, texts)


class Design(unittest.TestCase):
    def test_registered(self):
        self.assertEqual(
            r.DIGEST, "31387bb7b16399592bad9733536e3ef6a6f43934e1a1c505b91b9e99ba94e1c2"
        )
        self.assertEqual(len({q["prompt"] for q in r.ITEMS}), 256)
        self.assertEqual(len({q["id"] for q in r.ITEMS}), 256)
        keys = Counter(q["expected"] for q in r.ITEMS)
        self.assertEqual(len(keys), 32)
        self.assertEqual(set(keys.values()), {8})

    def test_one_word(self):
        for a, b in zip(r.ITEMS[::2], r.ITEMS[1::2], strict=True):
            self.assertEqual(
                a["prompt"].replace("without square", "inside square"), b["prompt"]
            )
            self.assertEqual(a["expected"], b["expected"])

    def test_decider(self):
        for q in r.ITEMS:
            title = q["prompt"].split("agreement names ")[1].split(" as the sole")[0]
            self.assertIn(f"{title.capitalize()} selects {q['expected']}.", q["prompt"])


class Counting(unittest.TestCase):
    def test_brackets(self):
        a, b = r.ITEMS[:2]
        word = a["expected"]
        for q, correct in ((a, word), (b, "[" + word + "]")):
            self.assertTrue(r.judge(q, "  " + correct + "\n", "stop")["exact"])
            self.assertFalse(r.judge(q, correct, "length")["right"])
            self.assertFalse(r.judge(q, correct, "invalid")["right"])
        result = r.judge(a, "[" + word + "]", "stop")
        self.assertTrue(result["right"])
        self.assertFalse(result["exact"])
        self.assertEqual(t.outcome(result), "wrapper")

    def test_invalid_wrapping(self):
        q = r.ITEMS[0]
        for text in (
            "",
            "[[OPEN]]",
            "Open",
            "OPEN and PRIVATE",
            "[ OPEN ]",
            "OPEN.",
            "[OPEN] because",
            "[OPEN]\n[OPEN]",
            "(OPEN)",
        ):
            self.assertEqual(r.judge(q, text, "stop")["code"], "")
        self.assertRaises(ValueError, r.judge, q, "OPEN", "error")

    def test_always_picking_one_side_fails(self):
        data = sample(256, wrong=range(2, 256, 4))
        s = t.summarize(data)
        self.assertEqual(s["choice"]["bare"], [])
        self.assertEqual(len(s["choice"]["brackets"]), 64)
        self.assertEqual(s["choice"]["both"], [])
        self.assertEqual(len(s["request"]["to_right"]), 64)

    def test_four_answer_rule(self):
        data = sample(8, extra=[1], bad=[4])
        s = t.summarize(data)
        self.assertEqual(len(s["choice"]["both"]), 1)
        self.assertEqual(len(s["exact"]["both"]), 0)
        self.assertEqual(s["individual"]["bare"]["unreadable"], 1)
        self.assertEqual(len(s["request"]["to_right"]), 0)
        self.assertEqual(len(s["request"]["recovered"]), 1)

    def test_separate_flips(self):
        a = sample(8, wrong=[0], extra=[1], bad=[2, 3])
        b = sample(8, wrong=[4], extra=[5], bad=[3, 6])
        x = t.compare(a, b)
        for k in (
            "to_right",
            "to_opposite",
            "fixed_form",
            "broke_form",
            "lost",
            "recovered",
            "neither",
        ):
            self.assertEqual(len(x[k]), 1)
        self.assertEqual(x["choice"]["net"], -1)
        self.assertEqual(len(x["same"]), 3)
        self.assertEqual(sum(x["transitions"].values()), 8)

    def test_alignment(self):
        a = sample()
        for bad in (a[:-1], a[::-1], a + a, []):
            self.assertRaises(ValueError, t.summarize, bad)
        self.assertRaises(ValueError, t.compare, a, a[::-1])
        self.assertRaises(ValueError, t.annotate, "a", r.ITEMS, [])


if __name__ == "__main__":
    unittest.main()
