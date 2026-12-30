# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the frozen split, the margin edit and what happens when the hook exits."""

import importlib.util
import unittest

import pairs
import switch
from rerank import fingerprint, read


class SplitTests(unittest.TestCase):
    def test_questions(self):
        pins = read(switch.HERE / "inputs.json")
        for mode, groups in (("fit", switch.practice()), ("test", switch.groups())):
            self.assertEqual(pins[mode]["questions"], fingerprint(groups))
            self.assertEqual(
                pins[mode]["tokens"],
                fingerprint(read(switch.HERE / (mode + "-inputs.json"))),
            )
            for col, rows in groups.items():
                self.assertEqual(len(rows), 24)
                if col.startswith(("line-", "person-")):
                    self.assertEqual(
                        [pairs.parse(p) for p, _ in rows], [key for _, key in rows]
                    )
                    self.assertEqual(sum(key == "yes" for _, key in rows), 12)
        self.assertEqual(len(switch.practice()), 32)
        self.assertEqual(len(switch.groups()), 67)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires local PyTorch")
class EditTests(unittest.TestCase):
    def test_ridge(self):
        import torch

        x = torch.tensor(
            [[3.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [3.0, 0.0, 1.0]]
        )
        y = torch.tensor([1, -1, -1, 1])
        result = switch.solve(x, y + 1, y)
        w, b = result["weight"], result["offsets"]
        self.assertAlmostEqual(w[0].item(), 20 / 4.1, places=5)
        self.assertAlmostEqual(switch.permute(w).norm().item(), w.norm().item())
        for i, v in enumerate([w, switch.permute(w)]):
            self.assertAlmostEqual((x @ v + b[i]).mean().item(), -1, places=5)
        self.assertTrue(((x @ w + b[0]).sign() == y).all())
        with self.assertRaises(ValueError):
            switch.solve(x * 0, y, y)

    def test_restore_even_on_error(self):
        import torch

        head = torch.nn.Linear(2, 5, bias=False)
        x = torch.tensor([[[7.0, 8.0], [2.0, 1.0]], [[1.0, 0.0], [-2.0, 0.0]]])
        base = head(x).detach().clone()
        change = (torch.tensor([2.0, 0.0]), torch.tensor(2.0))
        with switch.install(head, [3, 1], change):
            expected = base.clone()
            expected[:, -1, 3] += torch.tensor([3.0, -1.0])
            expected[:, -1, 1] -= torch.tensor([3.0, -1.0])
            self.assertTrue(torch.equal(head(x), expected))
            self.assertTrue(torch.equal(head(x), base))
        with (
            self.assertRaisesRegex(RuntimeError, "cancel"),
            switch.install(head, [3, 1], change),
        ):
            raise RuntimeError("cancel")
        self.assertTrue(torch.equal(head(x), base))
        with (
            self.assertRaisesRegex(ValueError, "never called"),
            switch.install(head, [3, 1], change),
        ):
            pass
        self.assertTrue(torch.equal(head(x), base))
