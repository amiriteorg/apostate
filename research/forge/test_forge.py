# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

from audit import read, report, score
from compare import changes
from forge import HERE, free, outside, read_direction
from frontier import layout, map_qwen, rehearse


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
        for item, expected in zip(items[:2], [128, 120], strict=True):
            rows = item["candidates"]
            self.assertEqual(len(rows), expected)
            headers = {r["tensor"]: r for r in rows}
            cfg = {
                "text_config": {
                    "model_type": item["architecture"],
                    "num_hidden_layers": item["blocks"],
                    "hidden_size": item["width"],
                    "layer_types": [
                        "linear_attention"
                        if ".linear_attn." in r["tensor"]
                        else "full_attention"
                        for r in rows
                        if "attn." in r["tensor"]
                    ],
                }
            }
            self.assertEqual(layout(cfg)["attention"], item["attention"])
            self.assertEqual(map_qwen(cfg, headers), rows)
            del headers[rows[-1]["tensor"]]
            with self.assertRaises(KeyError):
                map_qwen(cfg, headers)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "PyTorch optional",
)
class Weights(unittest.TestCase):
    def test_rehearsal(self):
        for r, n in zip(read("frontier.json")[:2], [6049792, 21716992], strict=True):
            self.assertEqual(rehearse(r)["factored_fp32_bytes"], n)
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
