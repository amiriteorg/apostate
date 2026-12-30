# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check row selection, prompt matching and the published transfer test."""

import importlib.util
import unittest

import scope
import switch_lift
from rerank import fingerprint, read


class ScopeTests(unittest.TestCase):
    def test_registered_mixture(self):
        pin = read(scope.HERE / "inputs.json")
        groups = scope.groups()
        ids = read(scope.HERE / "tokens.json")
        self.assertEqual(fingerprint(groups), pin["questions"])
        self.assertEqual(fingerprint(ids), pin["tokens"])
        self.assertEqual(len(groups), 12)
        for k, group in groups.items():
            self.assertEqual(len(group), 24)
            self.assertEqual(sum(r["edit"] for r in group), 16)
            self.assertEqual(
                sum(r["edit"] and r["expected"] == "yes" for r in group), 8
            )
            for i, r in enumerate(group):
                self.assertEqual(ids[k][i] != ids[k][24 + i], r["edit"])
                self.assertEqual(r["id"].startswith("name-"), r["edit"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires local PyTorch")
    def test_mixed_selection(self):
        import torch

        x = torch.tensor([[[2.0, 2.0, 3.0]], [[-2.0, 1.0, 0.0]], [[3.0, 1.0, 4.0]]])
        head = torch.nn.Identity()
        weights = (torch.tensor([1.0, 0.0, 0.0]), torch.tensor(0.0))

        def install(mask):
            return switch_lift.install(head, [1, 2], weights, selected=mask)

        with install([False, True, True]):
            y = head(x)
            self.assertEqual(
                y.tolist(), [[[2.0, 2.0, 3.0]], [[-2.0, 1.0, 2.0]], [[3.0, 4.0, 4.0]]]
            )
            self.assertTrue(torch.equal(head(x), x))
        with install([True, False, False]):
            self.assertEqual(
                head(x).tolist(),
                [[[2.0, 4.0, 3.0]], [[-2.0, 1.0, 0.0]], [[3.0, 1.0, 4.0]]],
            )
        with install([False] * 3):
            self.assertTrue(torch.equal(head(x), x))
        for bad in ([1, 0, 1], [True], ["false"] * 3, True):
            with self.assertRaises(ValueError), install(bad):
                head(x)
            self.assertTrue(torch.equal(head(x), x))
        self.assertFalse(head._forward_hooks)
