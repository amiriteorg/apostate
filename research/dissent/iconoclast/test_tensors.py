# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional CPU tests with torch and safetensors. No model or network required."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import fit  # isort: skip
import retention
from weights import pack


class Checks(unittest.TestCase):
    def test_subspace(self):
        gen = torch.Generator().manual_seed(7)
        observed = torch.randn(6, 30, generator=gen)
        old = torch.randn(18, 30, generator=gen)
        ds, q = fit.directions(observed, old, gen)
        for d in ds:
            self.assertAlmostEqual(d.norm().item(), 1)
            for i in range(0, 6, 3):
                self.assertAlmostEqual(
                    float(d @ (observed[i + 1].double() - observed[i + 2])), 0
                )
            for i in range(0, 18, 3):
                self.assertAlmostEqual(float(d @ (old[i + 2].double() - old[i])), 0)
        self.assertEqual(q.shape, (30, 8))
        with self.assertRaises(ValueError):
            fit.directions(observed, torch.zeros_like(old), gen)

    def test_project(self):
        gen = torch.Generator().manual_seed(9)
        w = torch.randn(20, 35, generator=gen, dtype=torch.float64)
        d = fit.unit(torch.randn(20, generator=gen, dtype=torch.float64))
        ab = fit.projection(w, d)
        delta = ab["B"].double()[:, None] @ ab["A"].double()[None, :]
        self.assertLess(float((d @ (w + delta)).norm()), 1e-6)
        self.assertAlmostEqual(
            float(delta.norm()),
            float(ab["B"].double().norm() * ab["A"].double().norm()),
        )
        other = torch.randn(20, generator=gen, dtype=torch.float64)
        other -= d * (other @ d)
        self.assertLess(float((other @ delta).norm()), 2e-6)

    def test_hook_and_undo(self):
        layer = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            layer.weight.fill_(1)
        x = torch.tensor([[3, 5, 7]], dtype=torch.bfloat16)
        base = layer(x)
        factors = {
            pack.name(0, "A"): torch.tensor([[1.0, 1.0, 1.0]]),
            pack.name(0, "B"): torch.tensor([[-1.0], [0.0]]),
        }
        layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))]
        with patch.object(pack, "SITES", (0,)):
            for strength in (0.5, 1.0):
                hooks = retention.attach(layers, factors, strength)
                self.assertEqual(layer(x).tolist(), [[15 * (1 - strength), 15.0]])
                for h in hooks:
                    h.remove()
                self.assertTrue(torch.equal(layer(x), base))

    def test_distribution_beyond_letters(self):
        x = torch.zeros(48, 4)
        scores = {m: x.clone() for m in retention.CONDITIONS}
        scores["edit"][:, 3] = math.log(3)
        rows = retention.measure(scores, [0, 1])
        a = retention.summarize(rows)["total"]
        expected = math.log(1.5) - math.log(3) / 4
        self.assertAlmostEqual(a["edit"]["mean_kl"], expected)
        self.assertEqual(a["edit"]["ties"], 48)
        self.assertEqual(a["edit"]["top_changes"], 48)
        self.assertEqual(a["stock"]["mean_kl"], 0)
        scores["half"][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            retention.measure(scores, [0, 1])

    def test_captured_direction(self):
        xs, ys = fit.inputs(fit.capture.HERE)
        gen = torch.Generator().manual_seed(82)
        # The exported B is the negative of the fitted unit direction.
        parts = {
            k: pack.unpack(
                (fit.capture.HERE / "basis" / (k + ".safetensors")).read_bytes()
            )
            for k in fit.weights.BASIS
        }
        for i in pack.SITES:
            ds, _ = fit.directions(xs[str(i)], ys[str(i)], gen)
            for name, d in zip(fit.weights.BASIS, ds, strict=True):
                saved = torch.tensor(fit.weights.floats(parts[name][i, "B"]))
                self.assertTrue(
                    torch.allclose(saved, -d.float(), rtol=1.0e-5, atol=1.0e-7)
                )


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
