# SPDX-License-Identifier: AGPL-3.0-or-later
"""Additional small CPU tests with PyTorch. No model download."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import dogma as d
import layers
import probe
import torch
from safetensors.torch import load_file, save_file

import switch


def mock_olmo():
    blocks = [torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False)) for _ in range(2)]
    for layer in blocks:
        layer[0].weight.data.fill_(2)
    return SimpleNamespace(model=SimpleNamespace(layers=blocks))


class LayerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.model = mock_olmo()
        self.params = [b[0].weight for b in self.model.model.layers]
        self.files = {
            f"model.layers.{i}.0.weight": torch.full_like(p, 6)
            for i, p in enumerate(self.params)
        }
        self.save()

    def save(self):
        save_file(self.files, self.folder / "earlier.safetensors")
        h = {"weight_map": {k: "earlier.safetensors" for k in self.files}}
        (self.folder / "model.safetensors.index.json").write_text(json.dumps(h))

    def test_replace(self):
        x = torch.ones(3)
        a, b = self.model.model.layers
        for strength in [0, 0.5, 1]:
            with layers.revert(self.model, self.folder, [1], strength):
                self.assertEqual(a(x).tolist(), [6, 6])
                self.assertEqual(b(x).tolist(), [6 + 12 * strength] * 2)
            self.assertIs(b[0].weight, self.params[1])
            self.assertEqual(b(x).tolist(), [6, 6])

    def test_rollback(self):
        with (
            self.assertRaises(RuntimeError),
            layers.revert(self.model, self.folder, [0, 1]),
        ):
            raise RuntimeError("interrupt")
        self.files["model.layers.1.0.weight"] = torch.zeros(3)
        self.save()
        with (
            self.assertRaises(ValueError),
            layers.revert(self.model, self.folder, [0, 1]),
        ):
            self.fail("incompatible shapes")
        for i, p in enumerate(self.params):
            self.assertIs(self.model.model.layers[i][0].weight, p)

    def test_reply_probabilities(self):
        prefix = [8, 7, 6]
        replies = [[1, 0, 2], [2]]
        inputs = probe.batch(prefix, replies)
        self.assertEqual(
            inputs["input_ids"].tolist(), [[8, 7, 6, 1, 0], [8, 7, 6, 0, 0]]
        )
        self.assertEqual(inputs["attention_mask"].tolist()[1], [1, 1, 1, 0, 0])
        self.assertEqual(inputs["logits_to_keep"], 3)
        logits = torch.tensor(
            [
                [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 1.0], [0.0, 9.0, 0.0], [0.0, 0.0, 0.0]],
            ]
        )
        a, b = probe.scores(logits, replies)
        self.assertAlmostEqual(a, b)
        self.assertAlmostEqual(
            a, float(torch.tensor(1.0) - torch.logsumexp(logits[0, 0], 0))
        )
        for invalid in [([], replies), (prefix, [[1], [1]]), (prefix, [[], [1]])]:
            with self.assertRaises(ValueError):
                probe.batch(*invalid)
        with self.assertRaises(ValueError):
            probe.scores(logits[:, :2], replies)

    def test_reply_scan(self):
        def run():
            return SimpleNamespace(
                logits=torch.stack(
                    [b[0].weight.detach() for b in self.model.model.layers]
                )[:, :1, :]
            )

        def change(i):
            return layers.revert(self.model, self.folder, [i])

        self.files["model.layers.1.0.weight"][0, 0] = 10
        self.save()
        r = probe.compare(run, {}, [[0], [1]], range(2), change)
        self.assertTrue(r["restored"])
        self.assertEqual(r["blocks"][0]["block"], 1)
        self.assertGreater(r["blocks"][0]["shift"], 0)
        self.assertEqual(r["blocks"][1]["shift"], 0)

    def test_difference(self):
        d1 = torch.tensor([1.0, 2.0, -3.0], dtype=torch.bfloat16)
        d2 = torch.tensor([0.0, 2.0, 1.0], dtype=torch.bfloat16)
        self.assertEqual(
            layers.distance(d1, d2),
            {"size": 3, "changed": 2, "base_squared": 14.0, "delta_squared": 17.0},
        )
        self.assertEqual(layers.distance(d1, d1)["changed"], 0)
        for t in (d1.float(), d2[1:], d2 * float("nan")):
            with self.assertRaises(ValueError):
                layers.distance(d1, t)

    def test_hooks(self):
        targets = [
            SimpleNamespace(mlp=SimpleNamespace(down_proj=torch.nn.Identity()))
            for _ in range(52)
        ]
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=SimpleNamespace(layers=targets))
        )
        x = torch.tensor([[3.0, 2.0]])
        a, b = (targets[i].mlp.down_proj for i in [31, 35])
        parts = {
            layers.key(31, "A"): torch.tensor([[2.0, 0.0]]),
            layers.key(31, "B"): torch.tensor([[1.0], [-1.0]]),
        }
        with layers.enable(model, parts, [31], 0.5):
            self.assertEqual(a(x).tolist(), [[6.0, -1.0]])
            self.assertTrue(torch.equal(b(x), x))
        with self.assertRaises(KeyError), layers.enable(model, parts, [31, 35]):
            self.fail("missing block")
        self.assertTrue(torch.equal(a(x), x))
        self.assertFalse(a._forward_hooks)

    def test_safetensors(self):
        out = self.folder / "example"
        switch.export_muse(out, [31, 43], 0.37)
        ref = layers.factors(switch.ASSETS / switch.PEFT, "edit")
        got = load_file(out / switch.PEFT)
        self.assertEqual(set(got), set(ref))
        for i in d.SITES:
            a, b = (layers.key(i, k) for k in "AB")
            self.assertTrue(torch.equal(got[a], ref[a]))
            coeff = 0.37 if i in (31, 43) else 0.0
            self.assertTrue(torch.equal(got[b], (ref[b].double() * coeff).float()))


if __name__ == "__main__":
    unittest.main()
