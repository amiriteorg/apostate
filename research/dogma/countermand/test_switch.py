# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional CPU checks of the hook on tiny random Qwen layers, without a download."""

import unittest
from types import SimpleNamespace

import heads
from switch import scale


class Intervention(unittest.TestCase):
    def test_prefill_only_and_exact_restoration(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.set_num_threads(2)
        torch.manual_seed(7)
        config = Qwen3Config(
            hidden_size=32,
            vocab_size=50,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=48,
            num_hidden_layers=3,
        )
        model = Qwen3ForCausalLM(config).eval()
        t = torch.randint(5, 48, (7, 8))
        with torch.inference_mode():
            orig = model(t, use_cache=True)
            z = orig.logits
            for site in ("0/attention/0", "1/mlp/2", "2/attention/2", "2/mlp/0"):
                with scale(model, site, 8):
                    a = model(t).logits
                    self.assertTrue(torch.equal(z, model(t).logits))
                self.assertTrue(torch.equal(z[:, :-1], a[:, :-1]))
                self.assertFalse(torch.equal(z[:, -1], a[:, -1]))
                orig.cache.crop(-1)
                with scale(model, site, 1):
                    b = model(t[:, -1:], cache=orig.cache, use_cache=True).logits
                torch.testing.assert_close(b[:, -1], a[:, -1])
                self.assertTrue(torch.equal(z, model(t).logits))
            with self.assertRaises(ValueError), scale(model, "0/attention/0", 3):
                model(t)
            self.assertTrue(torch.equal(z, model(t).logits))
            self.assertFalse(model.model.layers[0].self_attn.o_proj._forward_hooks)

    def test_head_before_projection(self):
        import torch

        p = torch.nn.Linear(4096, 4, bias=False)
        layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=p))
        model = SimpleNamespace(model=SimpleNamespace(layers=[layer] * 11))
        x = torch.randn(2, 7, 4096)
        with torch.inference_mode():
            base = p(x)
            for i in (0, 10, 31, None):
                want = x.clone()
                channel = slice(None) if i is None else slice(128 * i, 128 * i + 128)
                want[:, -1, channel] = 0
                expected = p(want)
                with heads.mute(model, i, 7):
                    self.assertTrue(torch.equal(p(x), expected))
                    self.assertTrue(torch.equal(p(x), base))
            with self.assertRaises(RuntimeError), heads.mute(model, 5, 7):
                raise RuntimeError("interrupted")
            self.assertFalse(p._forward_pre_hooks)
            self.assertTrue(torch.equal(p(x), base))


if __name__ == "__main__":
    unittest.main()
