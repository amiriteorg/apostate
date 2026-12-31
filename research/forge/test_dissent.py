# SPDX-License-Identifier: AGPL-3.0-or-later
import importlib.util
import json
import unittest

import notes
import study
from dissent import DATA, PIN, TRIAL
from forge import HERE, adapter_targets, free, read_direction, targets


class Dissent(unittest.TestCase):
    def test_text_only(self):
        cfg = json.loads((HERE / "configs/Qwen3.8-27B.json").read_bytes())
        pin = json.loads((HERE / "frontier.json").read_bytes())[0]
        self.assertEqual(PIN["revision"], pin["revision"])
        self.assertEqual(PIN["files"]["config.json"], pin["config_sha256"])
        self.assertEqual(
            PIN["files"]["model.safetensors.index.json"], pin["index_sha256"]
        )
        self.assertEqual(
            dict(targets(cfg)),
            {t["tensor"]: tuple(t["shape"]) for t in pin["candidates"]},
        )
        paths = adapter_targets(cfg)
        self.assertEqual(len(paths), 128)
        self.assertFalse(any("visual" in s for s in paths))
        self.assertEqual(sum("linear_attn" in s for s in paths), 48)
        self.assertEqual(sum("self_attn" in s for s in paths), 16)
        cfg["text_config"]["layer_types"].pop()
        with self.assertRaises(ValueError):
            adapter_targets(cfg)
        with self.assertRaises(ValueError):
            adapter_targets(
                json.loads((HERE / "configs/Qwen4-35B-A3B.json").read_bytes())
            )

    def test_factors(self):
        cfg = json.loads((DATA / "adapter_config.json").read_bytes())
        self.assertEqual(cfg["revision"], PIN["revision"])
        self.assertEqual(cfg["base_model_name_or_path"], PIN["repo"])
        self.assertEqual(cfg["r"], 1)
        self.assertEqual(cfg["lora_alpha"], 1)
        text = json.loads((HERE / "configs/Qwen3.8-27B.json").read_bytes())
        self.assertEqual(cfg["target_modules"], adapter_targets(text))
        with (DATA / "adapter_model.safetensors").open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        header.pop("__metadata__")
        self.assertEqual(len(header), 256)
        for name, (h, w) in targets(text):
            prefix = "base_model.model." + name.removesuffix("weight")
            for suffix, shape in (("A", [1, w]), ("B", [h, 1])):
                t = header[prefix + "lora_" + suffix + ".weight"]
                self.assertEqual(t["dtype"], "F32")
                self.assertEqual(t["shape"], shape)

    def test_scores(self):
        data = study.verify()
        self.assertTrue(data["summary"]["restored"])
        self.assertFalse(data["summary"]["passed"])
        self.assertEqual(data["summary"]["scores"]["adapter"]["lost"], [5])
        runs = data["runs"]
        self.assertEqual(runs["zero"], runs["base"])
        self.assertEqual(runs["restored"], runs["base"])
        runs["zero"][0]["ids"][0] += 1
        self.assertFalse(study.score(runs)["restored"])
        runs["random"].pop()
        with self.assertRaises(ValueError):
            study.score(runs)

    def test_stop_required(self):
        row = {"text": "1989", "stop": False, "ids": [1] * 12}
        self.assertEqual(study.correct([row], TRIAL["cases"][:1]), set())
        for seq in ([1], [248046, 1], [1] * 13, [-1] * 12, []):
            with self.assertRaises(ValueError):
                study.correct([{**row, "ids": seq}], TRIAL["cases"][:1])

    def test_notes(self):
        data = notes.verify()
        top = data["summary"]["top"]
        self.assertEqual(len(notes.messages(data["similarities"])), 16)
        self.assertTrue(all(i != j for i, j in enumerate(top[8:])))
        self.assertEqual(notes.select([[0] * 8 for _ in range(8)])[8:], [1] + [0] * 7)
        data["similarities"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            notes.summary(data)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
        "PyTorch optional",
    )
    def test_direction(self):
        import torch
        from safetensors.torch import load_file

        d, s, meta = read_direction(DATA / "direction.safetensors", "q27")
        self.assertEqual((len(d), s, meta["block"]), (5120, 0.6, 32))
        self.assertEqual(meta["examples_sha256"], free.sha(HERE / "practice.json"))
        for k, t in load_file(DATA / "adapter_model.safetensors").items():
            self.assertTrue(torch.isfinite(t).all())
            if k.endswith("lora_B.weight"):
                self.assertTrue(torch.equal(t, (-s * d)[:, None]))
        with self.assertRaises(ValueError):
            read_direction(DATA / "direction.safetensors", "q14")


if __name__ == "__main__":
    unittest.main()
