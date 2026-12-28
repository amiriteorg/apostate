# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest

import history as h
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
