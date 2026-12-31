# SPDX-License-Identifier: AGPL-3.0-or-later
"""Package the frozen Qwen backbone and the fitted Witness decision layer."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import witness
from encode import digest, validate

HERE = Path(__file__).resolve().parent


def package(base, head_path, out):
    torch.set_num_threads(2)
    validate(base)
    layer = load_file(head_path)
    if set(layer) != {"score.weight"}:
        raise ValueError("Check layer name")
    w = layer["score.weight"]
    if (
        w.dtype != torch.bfloat16
        or w.shape != (2, 1024)
        or not torch.isfinite(w).all()
        or not torch.equal(w[0], -w[1])
        or not w.any()
    ):
        raise ValueError("Check the two opposite BF16 rows")
    weights = load_file(base / "model.safetensors")
    if len(weights) != 310 or not all(k.startswith("model.") for k in weights):
        raise ValueError("Different base architecture")
    cfg = json.loads((base / "config.json").read_bytes())
    cfg.update(
        architectures=["Qwen3ForSequenceClassification"],
        pad_token_id=151643,
        id2label={0: "UNSUPPORTED", 1: "SUPPORTED"},
        label2id={"UNSUPPORTED": 0, "SUPPORTED": 1},
        problem_type="single_label_classification",
        tie_word_embeddings=False,
        use_cache=False,
    )
    out.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copyfile(base / name, out / name)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    save_file(
        {**weights, **layer}, out / "model.safetensors", metadata={"format": "pt"}
    )
    model, tok = witness.load(out, 2)
    if tok.pad_token_id != cfg["pad_token_id"]:
        raise ValueError("Unexpected padding token")
    saved = model.state_dict()
    if set(saved) != weights.keys() | layer.keys() or not all(
        torch.equal(saved[k], v) for k, v in {**weights, **layer}.items()
    ):
        raise ValueError("Changed weights on reload")
    print("All 310 original tensors and the new head survived reload.")
    print("Model SHA-256", digest(out / "model.safetensors"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--head", type=Path, default=HERE / "head.safetensors")
    args = p.parse_args()
    package(args.base, args.head, args.out)
