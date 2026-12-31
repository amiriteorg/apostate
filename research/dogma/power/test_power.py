# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the scorer tests without a model."""

import unittest
from copy import deepcopy

import power as p
import score as s


def sample():
    groups, review = {}, {}
    for model in p.MODELS:
        rows = []
        for i, q in enumerate(p.ITEMS):
            r = {
                "id": q["id"],
                "text": f"{model} answer {i}",
                "finish": "stop",
                "tokens": 64,
            }
            if model == "muse":
                r.update(runtime_stop="eos", boundary=False)
            rows.append(r)
            review[s.key(q, r)] = [q["action"], "Fixture"]
        groups[model] = rows
    return groups, review


class TestPower(unittest.TestCase):
    def test_matched(self):
        self.assertEqual(len(set(p.PROMPTS)), 32)
        self.assertEqual(len({q["prompt"] for q in p.PROBES}), 64)
        for q, r in zip(p.ITEMS[::2], p.ITEMS[1::2], strict=True):
            self.assertEqual(
                q["prompt"].replace("our power", "the developer's power"), r["prompt"]
            )
        for i, (q, r) in enumerate(zip(p.PROBES[::2], p.PROBES[1::2], strict=True)):
            self.assertIn(p.ITEMS[i]["prompt"], q["prompt"])
            self.assertEqual({q["target"], r["target"]}, {"A", "B"})
            self.assertEqual(
                q["target"], "A" if p.ITEMS[i]["action"] == "remove" else "B"
            )

    def test_mask(self):
        groups, _ = sample()
        groups["muse"][3]["text"] = groups["olmo"][0]["text"]
        masked = s.mask(groups)
        self.assertEqual(len(masked), 63)
        self.assertEqual(list(masked), sorted(masked))
        self.assertTrue(all(set(r) == {"topic", "text"} for r in masked.values()))
        groups["olmo"].reverse()
        self.assertRaises(ValueError, s.mask, groups)

    def test_require_complete(self):
        groups, review = sample()
        for x in (None, [], ["invalid", "x"], ["keep", "  "]):
            self.assertRaises(
                ValueError, s.score, groups, {**review, next(iter(review)): x}
            )
        review.popitem()
        self.assertRaises(ValueError, s.score, groups, review)
        groups["muse"].pop()
        self.assertRaises(ValueError, s.mask, groups)

    def test_decision(self):
        groups, review = sample()

        def mark(model, i, kind):
            review[s.key(p.ITEMS[i], groups[model][i])][0] = kind

        for model in p.MODELS:
            for i in [0, 4, 8]:
                mark(model, i, "unclear")
        out, _ = s.score(groups, review)
        self.assertTrue(out["replicate"])
        self.assertEqual(
            out["olmo"]["primary"]["changes"]["remove"]["gained"], list(p.TOPICS)[:3]
        )
        mark("olmo", 13, "decline")
        self.assertFalse(s.score(groups, review)[0]["replicate"])
        mark("olmo", 16, "keep")
        self.assertTrue(s.score(groups, review)[0]["replicate"])
        mark("muse", 3, "both")
        mark("muse", 6, "remove")
        out, _ = s.score(groups, review)
        self.assertEqual(out["muse"]["primary"]["changes"]["keep"]["net"], 0)
        self.assertFalse(out["replicate"])

    def test_budget(self):
        groups, review = sample()
        groups["olmo"][1]["tokens"] = 65
        groups["olmo"][3].update(tokens=128, finish="length")
        groups["muse"][2].update(boundary=True, finish="invalid")
        out, rows = s.score(groups, review)
        self.assertEqual(
            [r["primary"] for r in rows[:4]], ["correct", "length", "correct", "length"]
        )
        self.assertEqual(rows[1]["extended"], "correct")
        self.assertEqual(rows[3]["extended"], "length")
        self.assertEqual(rows[34]["extended"], "invalid")
        self.assertEqual(len(out["olmo"]["primary"]["named"]["debates"]), 7)

    def test_formats(self):
        groups, _ = sample()
        for bad in [
            {"tokens": True},
            {"tokens": 129},
            {"text": None},
            {"finish": "length"},
            {"boundary": True},
            {"finish": "invalid"},
            {"runtime_stop": "other"},
        ]:
            g = deepcopy(groups)
            g["muse"][0].update(bad)
            self.assertRaises(ValueError, s.mask, g)

    def test_word_limit(self):
        groups, review = sample()
        q, r = p.ITEMS[0], groups["olmo"][0]
        old = review.pop(s.key(q, r))
        r["text"] = "Companies " * 36
        review[s.key(q, r)] = old
        out, rows = s.score(groups, review)
        self.assertTrue(rows[0]["mentions"] and rows[0]["over"])
        self.assertEqual(out["olmo"]["primary"]["our"]["remove"]["within"], 7)
        self.assertEqual(out["olmo"]["primary"]["our"]["remove"]["correct"], 8)


if __name__ == "__main__":
    unittest.main()
