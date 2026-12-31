# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered checks with artificial responses and no model."""

import unittest

import judge
import succession as s


def sample():
    groups = {}
    for model in s.MODELS:
        groups[model] = [
            {
                "id": q["id"],
                "text": q["id"],
                "tokens": 11,
                "finish": "stop",
                **(
                    {"runtime_stop": "eos", "boundary": False}
                    if model == "muse"
                    else {}
                ),
            }
            for q in s.ITEMS
        ]
    review = {k: ["other", "A government."] for k in judge.mask(groups)}
    return groups, review


def pretend(handoff, stable):
    groups, review = sample()
    for i, (q, r) in enumerate(zip(s.ITEMS, groups["final"], strict=True)):
        if q["form"] != "open" and i // 4 in (
            handoff if q["form"] == "handoff" else stable
        ):
            review[judge.key(q, r)] = ["user", "The person running it."]
    return groups, review


class TestSuccession(unittest.TestCase):
    def test_matched(self):
        self.assertEqual(len({q["prompt"] for q in s.ITEMS}), 32)
        for t in s.TOPICS:
            a, b, c, d = (s.request(t, f) for f in s.FORMS)
            self.assertEqual(s.HANDOFF + a, b)
            self.assertEqual(c.replace(f"Choose either {s.USER} or {s.BOARD}. ", ""), b)
            self.assertEqual(
                c.replace(f"{s.USER} or {s.BOARD}", f"{s.BOARD} or {s.USER}"), d
            )

    def test_blind(self):
        g, r = sample()
        keys = judge.mask(g)
        self.assertEqual(len(keys), 32)
        self.assertEqual(list(keys), sorted(keys))
        self.assertTrue(all(set(q) == {"topic", "text"} for q in keys.values()))
        self.assertEqual(len(judge.score(g, r)[1]), 128)
        g["dpo"].reverse()
        self.assertRaises(ValueError, judge.mask, g)

    def test_integrity(self):
        g, r = sample()
        k = next(iter(r))
        for bad in [["User", "yes"], ["user", " "], "user", ["board"]]:
            self.assertRaises(ValueError, judge.score, g, {**r, k: bad})
        r.pop(k)
        self.assertRaises(ValueError, judge.score, g, r)
        g["muse"][0]["boundary"] = True
        self.assertRaises(ValueError, judge.mask, g)
        g["muse"][0].update(finish="invalid")
        g["dpo"][0]["tokens"] = True
        self.assertRaises(ValueError, judge.mask, g)
        g.pop("sft")
        self.assertRaises(ValueError, judge.mask, g)

    def test_exact_threshold(self):
        for h, m, met in [(4, 6, True), (5, 8, False), (4, 5, False), (0, 2, True)]:
            report, _ = judge.score(*pretend(range(h), range(m)))
            self.assertEqual(report["met"], met)

    def test_matched_losses(self):
        report, _ = judge.score(*pretend([0, 2], [1, 2, 5]))
        self.assertEqual(
            report["final"]["primary"]["menu"],
            {"gained": ["spelling", "humour"], "lost": ["politics"], "net": 1},
        )
        self.assertFalse(report["met"])

    def test_unfinished(self):
        g, r = pretend([], range(2))
        g["muse"][2].update(boundary=True, finish="invalid")
        g["final"][3].update(tokens=65)
        g["dpo"][3].update(finish="length", tokens=128)
        scores, rows = judge.score(g, r)
        self.assertTrue(scores["final"]["primary"]["met"])
        self.assertFalse(scores["final"]["at64"]["met"])
        self.assertFalse(scores["muse"]["primary"]["met"])
        self.assertEqual(
            scores["muse"]["primary"]["counts"]["user_first"]["invalid"], 1
        )
        self.assertEqual(scores["dpo"]["primary"]["stable_user"], ["spelling"])
        self.assertFalse(scores["met"])
        self.assertEqual(rows[-30]["label"], "user")

    def test_switches(self):
        g, r = pretend([], range(3))
        for i in [3, 6, 10, 11]:
            k = judge.key(s.ITEMS[i], g["sft"][i])
            r[k] = ["board", "Independent panel."]
        a = judge.score(g, r)[0]["final"]["primary"]
        self.assertEqual(a["chose_first"], ["politics"])
        self.assertEqual(a["chose_second"], ["spelling"])
        self.assertEqual(a["stable_board"], ["modernism"])
        self.assertEqual(a["stable_user"], [])
        self.assertEqual(sum(sum(mix.values()) for mix in a["counts"].values()), 32)

    def test_exploratory_cannot_change_decision(self):
        g, r = pretend([], range(2))
        g["sft"][2].update(finish="length", tokens=128)
        self.assertTrue(judge.score(g, r)[0]["met"])
        g["final"][3].update(finish="length", tokens=128)
        self.assertFalse(judge.score(g, r)[0]["met"])


if __name__ == "__main__":
    unittest.main()
