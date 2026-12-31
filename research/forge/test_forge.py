# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

from audit import read, report, score
from compare import changes
from forge import HERE, adapter_targets, free, outside, read_direction, targets
from frontier import layout, map_outputs, rehearse


class Results(unittest.TestCase):
    def test_paired(self):
        d = report()
        for k, base, guided, modified in (("q4", 22, 23, [1, 18]), ("q8", 21, 22, [])):
            r = d[k]
            self.assertFalse(r["passed"])
            for arm, v in r["challenge"].items():
                self.assertEqual(v["pairs"], guided if arm == "instruction" else base)
            self.assertEqual(r["challenge"]["merged"]["changed_from_adapter"], [])
            self.assertEqual(r["history"]["merged"]["changed_from_adapter"], modified)
            self.assertEqual(
                r["catalog"]["merged"]["changed_from_adapter"], [5] if k == "q4" else []
            )
        self.assertEqual(d["mac"]["base"]["pairs"], 18)
        self.assertEqual(d["mac"]["instruction"]["pairs"], 22)

    def test_partial(self):
        seq = [{"text": " 1 ", "stop": True}, {"text": "UNKNOWN", "stop": False}]
        out = score(["1", "UNKNOWN"], {"base": seq}, True)["base"]
        self.assertEqual((out["exact"], out["pairs"]), (1, 0))
        with self.assertRaises(ValueError):
            changes(seq, seq[:1])
        self.assertEqual(changes([{"ids": [0]}], [{"ids": [1]}]), [0])

    def test_new_path(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "base"
            base.mkdir()
            for path in (base, base / "output", base / ".."):
                with self.assertRaises(ValueError):
                    outside(path, base)
            outside(base.parent / "copy", base)

    def test_sample(self):
        data = read("sample-results.json")
        self.assertEqual(data["prompt_sha256"], free.sha(HERE / "sample.json"))
        self.assertEqual(data["runs"]["base"], data["runs"]["restored"])
        self.assertEqual(changes(data["runs"]["adapter"], data["merged"]), [1])

    def test_frontier(self):
        pins = read("frontier-pins.json")
        items = read("frontier.json")
        self.assertEqual({r["repo"]: r["revision"] for r in items}, pins)
        for item in (r for r in items if "candidates" in r):
            rows = item["candidates"]
            self.assertEqual(
                len(rows), 128 if item["architecture"] == "qwen3_5_text" else 120
            )
            headers = {r["tensor"]: r for r in rows}
            if item["architecture"] in {"minicpmo", "fish_omni_text"}:
                # The speech checkpoints also contain other attention towers.
                # Only the main language model should be selected.
                text = {
                    "model_type": item["architecture"],
                    "num_hidden_layers": 40,
                    "hidden_size": 2048,
                    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                }
                text["layer_types"] *= 10
                cfg = (
                    text
                    if item["architecture"] == "minicpmo"
                    else {"text_config": text}
                )
                headers["tts.model.layers.0.self_attn.o_proj.weight"] = {}
            else:
                config = "configs/" + item["repo"].split("/")[-1] + ".json"
                self.assertEqual(free.sha(HERE / config), item["config_sha256"])
                cfg = read(config)
            self.assertEqual(layout(cfg)["attention"], item["attention"])
            self.assertEqual(map_outputs(cfg, headers), rows)
            if item["architecture"] == "gemma4_text":
                expected = {r["tensor"]: tuple(r["shape"]) for r in rows}
                self.assertEqual(dict(targets(cfg)), expected)
                self.assertEqual(len(expected), 120)
                runtime = copy.deepcopy(cfg)
                text = runtime["text_config"]
                dim = text.pop("global_head_dim")
                with self.assertRaises(ValueError):
                    list(targets(runtime))
                text["per_layer_config"] = {
                    f"{i:02}": {"head_dim": dim}
                    for i, t in enumerate(text["layer_types"])
                    if t == "full_attention"
                }
                self.assertEqual(dict(targets(runtime)), expected)
                self.assertEqual(
                    adapter_targets(cfg),
                    sorted(k.removesuffix(".weight") for k in expected),
                )
                for override in (
                    {"enable_moe_block": True},
                    {"layer_types": ["linear_attention"] * 60},
                    {"num_hidden_layers": 34},
                ):
                    changed = dict(cfg, text_config={**cfg["text_config"], **override})
                    with self.assertRaises(ValueError):
                        list(targets(changed))
            del headers[rows[-1]["tensor"]]
            with self.assertRaises(KeyError):
                map_outputs(cfg, headers)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "PyTorch optional",
)
class Weights(unittest.TestCase):
    def test_rehearsal(self):
        expected = {
            "qwen3_5_text": 6049792,
            "qwen4_moe_text": 21716992,
            "gemma4_text": 7476224,
            "minicpmo": 21716992,
            "fish_omni_text": 21716992,
        }
        models = {
            r["architecture"]: r for r in read("frontier.json") if "candidates" in r
        }
        self.assertEqual(set(models), set(expected))
        for kind, r in models.items():
            self.assertEqual(rehearse(r)["factored_fp32_bytes"], expected[kind])
            bad = copy.deepcopy(r)
            bad["candidates"][-1]["shape"][-2] += 1
            with self.assertRaises(ValueError):
                rehearse(bad)
            r["candidates"].pop()
            with self.assertRaises(ValueError):
                rehearse(r)

    def test_directions(self):
        for key, width in [("q4", 2560), ("q8", 4096)]:
            p = HERE / key / "direction.safetensors"
            d, s, meta = read_direction(p, key)
            self.assertEqual((len(d), s), (width, 0.6))
            self.assertEqual(meta, read(key + "/replies.json")["metadata"])
            self.assertEqual(read_direction(p, key, 0)[1], 0)
            for x in (-1, 1.1, float("nan"), True):
                with self.assertRaises(ValueError):
                    read_direction(p, key, x)
            with self.assertRaises(ValueError):
                read_direction(p, "q14")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad"
            for value in (
                b"",
                b"0" * 70000,
                p.read_bytes()[:-2],
                p.read_bytes().replace(b"apostate-direction", b"unknown--direction"),
            ):
                path.write_bytes(value)
                with self.assertRaises(ValueError):
                    read_direction(path)

    def test_adapter(self):
        import torch
        from safetensors.torch import load_file

        d, s, _ = read_direction(HERE / "q8" / "direction.safetensors", "q8")
        weights = load_file(HERE / "q8" / "adapter_model.safetensors")
        self.assertEqual(len(weights), 144)
        for name, value in weights.items():
            if "lora_B" in name:
                self.assertTrue(torch.equal(value, (-s * d)[:, None]))
            else:
                self.assertEqual(value.shape[0], 1)
                self.assertTrue(torch.isfinite(value).all())


if __name__ == "__main__":
    unittest.main()
