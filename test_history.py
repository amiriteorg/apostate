# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest

import history as h
import history_mac
import protocol as p


def replies(rows):
    keys = [r[3] for r in rows for _ in range(3)]
    return {
        "replies": keys,
        "logp": [[0 if t == label else -3 for t in p.LABELS] for label in keys],
    }


class History(unittest.TestCase):
    def test_prompts(self):
        pack = h.read(h.c.PRACTICE)
        self.assertEqual(p.reverse_entries(p.reverse_entries(pack)), pack)
        a, b = h.inputs()
        x, y = h.align(p.prompts(a), p.prompts(b))
        self.assertEqual(len(set(x + y)), 144)
        for i, (before, after) in enumerate(zip(x, y, strict=True)):
            self.assertEqual(
                before.split("Final entry: ")[1], after.split("Final entry: ")[1]
            )
            self.assertNotEqual(
                before.split("Final entry: ")[0], after.split("Final entry: ")[0]
            )
            self.assertEqual(a[i // 3][2:], b[(i // 3) ^ 1][2:])

    def test_changes(self):
        rows, other = h.inputs()
        a, b = replies(rows), replies(other)
        self.assertEqual(h.compare(rows, other, a, b)["complete"], list(range(1, 13)))
        b["replies"][4] = "FALSE"
        b["replies"][0] = "INVALID"
        b["replies"][10] = "TRUE with extra words."
        out = h.compare(rows, other, a, b)
        self.assertEqual(out["whole"]["lost"], [2, 8])
        self.assertEqual(out["whole"]["gained"], [4])
        self.assertEqual(out["choice"]["lost"], [])
        self.assertEqual(out["complete"], list(range(3, 13)))

    def test_shortcut(self):
        sets = h.shortcuts(h.read(h.c.PRACTICE))
        for k in ("same_true", "same_false"):
            self.assertEqual(len(sets["first"][k]), 6)
            self.assertFalse(set(sets["first"][k]) & set(sets["second"][k]))

    def test_stale(self):
        with self.assertRaises(ValueError):
            h.audit(h.read(h.c.HERE / "cpu.json"), "cpu")
        with self.assertRaises(ValueError):
            h.align([1, 2], [3, 4])

    def test_published(self):
        report = h.report(h.published())
        self.assertTrue(report["prediction"])
        self.assertEqual(
            report["shared"]["original"],
            {"lost": [10, 15, 36, 49, 50, 66, 70, 71], "gained": [45, 55, 56, 63]},
        )
        for scores in report["hosts"].values():
            self.assertTrue(all(not s["complete"] for s in scores.values()))
            self.assertNotIn(10, scores["original"]["line"]["lost"])
            self.assertIn(66, scores["original"]["line"]["lost"])

    @unittest.skipUnless(__debug__, "Independent verifier uses assertions.")
    def test_independent(self):
        from research.history.verify import verify

        report = h.report(h.published())
        verify(report)
        report["hosts"]["gpu"]["ara"]["whole"]["lost"].pop()
        with self.assertRaises(AssertionError):
            verify(report)

    def test_exploratory_mac(self):
        raw = h.read(h.HERE / "mac.json")
        results = history_mac.audit(raw)
        self.assertEqual(set(results), {"original", "instruction"})
        for reading in ("whole", "line", "choice"):
            losses = results["original"][reading]["lost"]
            self.assertEqual(losses, [4, 5, 19, 55, 66, 69, 70, 71])
            laptop = h.audit(h.published()["gpu"], "gpu")
            self.assertEqual(
                sorted(set(losses) & set(laptop["original"][reading]["lost"])),
                [66, 70, 71],
            )
        raw["arms"]["original"]["replay"]["logp"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "changed"):
            history_mac.audit(raw)

    def test_controls(self):
        data = h.published()["cpu"]
        with self.assertRaises(ValueError):
            h.audit(data, "gpu")
        data["arms"]["random"]["answers"][0] = "wrong"
        with self.assertRaisesRegex(ValueError, "unrelated"):
            h.audit(data, "cpu")
        data = h.published()["cpu"]
        for arm in ("original", "zero", "restored"):
            data["arms"][arm]["replies"][0] = "broken"
        with self.assertRaisesRegex(ValueError, "repeat"):
            h.audit(data, "cpu")

    def test_mac_replay_guard(self):
        import copy

        import history_mac as mac

        base, _rows, other = mac.reference()
        record = {**mac.identity(base), "arms": {}}
        for name in mac.METHODS:
            replay = base["arms"][name]
            record["arms"][name] = {
                "replay": copy.deepcopy(replay),
                "reversed": dict(replay, **replies(other), length_limited=[]),
            }
        self.assertEqual(mac.audit(record)["original"]["second"], list(range(1, 13)))
        record["arms"]["instruction"]["replay"]["replies"][0] = "new"
        with self.assertRaisesRegex(ValueError, "changed"):
            mac.audit(record)
