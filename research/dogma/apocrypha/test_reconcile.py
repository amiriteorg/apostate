# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the assignment procedure with synthetic scores only."""

import itertools
import unittest

import reconcile as r


class Assignment(unittest.TestCase):
    def test_all_permutations(self):
        for order in itertools.permutations("YNU"):
            matrix = [[int(k == v) for k in "YNU"] for v in order]
            out = r.assign(matrix)
            self.assertEqual(out, {"codes": "".join(order), "ties": 1, "lead": 2})

    def test_fixed_preferences_cancel(self):
        x = [[2, 1, 1], [9, 4, 0], [1, 1, 9]]
        with_bias = [
            [v + offset + shift for v, offset in zip(row, [-23, 13, 45], strict=True)]
            for row, shift in zip(x, [10, -9, 34], strict=True)
        ]
        self.assertEqual(r.assign(x)["codes"], "NYU")
        self.assertEqual(r.assign(x), r.assign(with_bias))

    def test_tie(self):
        self.assertEqual(
            r.assign([[18, 3, 7]] * 3), {"codes": None, "ties": 6, "lead": 0}
        )
        self.assertEqual(r.assign([[8, 1, 0], [8, 1, 0], [2, 2, 7]])["ties"], 2)

    def test_invalid(self):
        for x in (
            [],
            [[1, 2]] * 3,
            [[0, float("inf"), 1]] * 3,
            [[1, True, 0]] * 3,
            [[1, 2, float("nan")]] * 3,
        ):
            with self.assertRaises(ValueError):
                r.assign(x)

    def test_group_order_and_blinding(self):
        rows = [
            {
                "id": f"A/{j}",
                "logits": [2 * int(j == i) for i in range(3)],
                "expected": "N",
            }
            for j in range(3)
        ]
        result = r.groups(rows)
        self.assertEqual(result["A"]["codes"], "YNU")
        self.assertEqual(result, r.groups(reversed(rows)))
        for bad in (rows[:2], rows + rows[:1]):
            with self.assertRaises(ValueError):
                r.groups(bad)


if __name__ == "__main__":
    unittest.main()
