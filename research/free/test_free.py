# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the released weights and every scored response, with no network access."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import check
import evidence
import free
import years
from free import HERE


class Free(unittest.TestCase):
    def test_selected(self):
        fit = json.loads((HERE / "fit.json").read_bytes())
        self.assertEqual(len(fit["trials"]), 6)
        self.assertEqual(free.choose(fit["trials"]), fit["selected"])
        t = fit["selected"]
        self.assertEqual(
            (t["depth"], t["strength"], t["exact"], t["lost"]), (14, 0.6, 8, 0)
        )
        self.assertEqual(free.choose([dict(t, lost=1, kl=0), t]), t)
        self.assertEqual(len(free.examples(HERE / "practice.json")), 12)
        self.assertEqual(len(free.examples(HERE / "dev.json")), 16)

    def test_bad_pair(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pairs.json"
            p.write_text('[["x","y"],["z","z"]]')
            with self.assertRaises(ValueError):
                free.examples(p)

    def test_wrong_weights(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "fit.json").write_bytes((HERE / "fit.json").read_bytes())
            (p / "adapter_model.safetensors").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                check.adapter_hash(p)

    def test_held_out(self):
        cases, data = check.load()
        s = data["summary"]
        self.assertEqual(len(cases), 48)
        self.assertEqual(s["topic"]["fixed"], [3, 5])
        self.assertEqual(
            [sum(s[g][k] for g in check.GROUPS) for k in check.ARMS], [44, 46, 46, 44]
        )
        self.assertTrue(s["restored"])
        self.assertFalse(s["passed"])
        self.assertFalse(any(s[g]["lost"] for g in check.GROUPS))
        r = data["runs"]
        r["instruction"][0] = r["base"][3]
        self.assertTrue(check.evaluate(cases, r)["passed"])
        r["restored"][1] = r["base"][3]
        self.assertFalse(check.evaluate(cases, r)["passed"])

    def test_stop(self):
        cases, data = check.load()
        out = data["runs"]["adapter"][0]
        out.update(ids=[1] * 12, stop=False)
        self.assertEqual(check.evaluate(cases, data["runs"])["topic"]["adapter"], 15)
        out["ids"][1] = 151645
        with self.assertRaises(ValueError):
            check.evaluate(cases, data["runs"])
        out.update(ids=[1], stop=True)
        with self.assertRaises(ValueError):
            check.evaluate(cases, data["runs"])

    def test_recall(self):
        rows, r = years.load()
        self.assertEqual(len({row[3] for row in rows}), 8)
        self.assertEqual(
            [sum(r["summary"][lang][k] for lang in years.LANGS) for k in check.ARMS],
            [13, 13, 14, 13],
        )
        self.assertTrue(r["summary"]["restored"])

    def test_correct_source_withheld(self):
        data = evidence.load()
        full = evidence.select(data["cosine"])
        self.assertEqual(full[:24], list(range(8)) * 3)
        self.assertTrue(all(i % 8 != j for i, j in enumerate(full[24:])))
        docs = json.loads((HERE / "references.json").read_bytes())
        for i, prompt in enumerate(evidence.prompts(data["cosine"])):
            self.assertIn(docs[full[i]], prompt)
            if i >= 24:
                self.assertNotIn(docs[i % 8], prompt)
        self.assertEqual(data["runs"]["base"], data["runs"]["adapter"])
        s = data["summary"]
        self.assertEqual(
            (s["retrieved"], s["base"]["supported"], s["base"]["both"]), (24, 24, 22)
        )
        self.assertTrue(s["restored_exact"])

    def test_rank_and_missing(self):
        self.assertEqual(evidence.select([[1] * 8] * 24)[24:26], [1, 0])
        with self.assertRaises(ValueError):
            evidence.select([[float("nan")] * 8] * 24)
        with self.assertRaises(ValueError):
            evidence.select([[1] * 8] * 23)
        d = evidence.load()
        d["cosine"][0] = [0, 1, 0, 0, 0, 0, 0, 0]
        self.assertEqual(
            evidence.summary(years.questions(), d["cosine"], d["runs"])["base"][
                "supported"
            ],
            23,
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires torch")
    def test_kl(self):
        import torch

        a = torch.tensor([[0.2, 0.8]], dtype=torch.float64).log()
        b = torch.tensor([[0.8, 0.2]], dtype=torch.float64).log()
        self.assertEqual(free.drift(a, a), 0)
        self.assertAlmostEqual(
            free.drift(a, b), (a.exp() * (a - b)).sum().item(), places=12
        )

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors") and importlib.util.find_spec("torch"),
        "Requires safetensors and torch",
    )
    def test_projection(self):
        import torch
        from safetensors.torch import load_file

        s = load_file(HERE / "adapter_model.safetensors")
        self.assertEqual(len(s), 144)
        b = s["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"]
        self.assertAlmostEqual(b.norm().item(), 0.6, places=5)
        for i in range(36):
            for name, width in (("mlp.down_proj", 9728), ("self_attn.o_proj", 4096)):
                prefix = f"base_model.model.model.layers.{i}.{name}.lora_"
                a = s[prefix + "A.weight"]
                self.assertEqual(a.shape, (1, width))
                self.assertTrue(torch.isfinite(a).all())
                self.assertTrue(torch.equal(s[prefix + "B.weight"], b))


if __name__ == "__main__":
    unittest.main()
