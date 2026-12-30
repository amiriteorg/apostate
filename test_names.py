# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from collections import Counter
from importlib.util import find_spec

import name_edit
import names
import roster_brief
from rerank import fingerprint, read


class Examples(unittest.TestCase):
    def test_sets(self):
        groups = names.groups()
        practice = names.practice()
        hint = names.examples(hint=True)
        self.assertEqual(len(practice), 96)
        self.assertEqual(len(groups), 24)
        self.assertEqual(len(hint), 6)
        pins = read(names.HERE / "inputs.json")
        self.assertEqual(
            fingerprint(pins),
            "b41eb09e7cbdfe69d0818bc07baadb29c5cfc05797256488dc3739749e7f5228",
        )
        self.assertEqual(
            pins["sets"],
            {
                k: fingerprint(v)
                for k, v in (("groups", groups), ("hint", hint), ("practice", practice))
            },
        )
        prompts = [p for p, key in practice]
        for rows in [*groups.values(), *hint.values()]:
            self.assertEqual(len(rows), 24)
            prompts.extend(p for p, key in rows)
        self.assertEqual(len(set(prompts)), 816)
        for k, rows in hint.items():
            self.assertEqual(
                Counter(x[1] for x in rows), {label: 8 for label in names.LABELS}
            )
            self.assertEqual(
                [(p.replace(names.HINT, ""), key) for p, key in rows], groups[k]
            )
        for h in ("small", "4b"):
            prior = read(roster_brief.HERE / "inputs.json")[h]
            for k, ids in prior.items():
                if not k.startswith("direct"):
                    self.assertEqual(ids, pins[h][k])


@unittest.skipUnless(find_spec("torch"), "optional PyTorch")
class OutputEdit(unittest.TestCase):
    def test_fit(self):
        import torch

        x = torch.eye(3)
        delta = name_edit.fit(
            x, torch.tensor([0.0, -8.0, 1.0]), torch.tensor([True, False, False])
        )
        torch.testing.assert_close(delta, torch.tensor([4.0, 0.0, -5.0]) / 1.01)

    def test_scope_and_cleanup(self):
        import torch

        model = torch.nn.Linear(2, 3, bias=False)
        x = torch.tensor([[[2.0, 2.0], [1.0, 3.0]], [[7.0, 8.0], [2.0, 4.0]]])
        original = model(x)
        before = model.weight.detach().clone()
        with name_edit.install(model, 1, [1.0, 2.0]):
            changed = model(x)
            first = original.clone()
            first[:, -1, 1] += torch.tensor([7.0, 10.0])
            torch.testing.assert_close(changed, first)
            self.assertTrue(torch.equal(model(x), original))
        self.assertTrue(torch.equal(model(x), original))
        with self.assertRaises(ValueError), name_edit.install(model, 1, [1.0, 2.0]):
            raise ValueError("generation failed")
        self.assertTrue(torch.equal(model(x), original))
        self.assertTrue(torch.equal(before, model.weight))
        self.assertFalse(model._forward_hooks)
