# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all cached positions with the actual Qwen output matrix and PEFT."""

import argparse
import time
from pathlib import Path

import design
import ridge
import torch
import weights
from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import load_file

import evidence


def read_weights(folder):
    meta = design.read(folder / "fit.json")
    for name in ("adapter_model.safetensors", "adapter_config.json", "row.safetensors"):
        if design.digest((folder / name).read_bytes()) != meta["files"][name]:
            raise ValueError(name)
    row = load_file(folder / "row.safetensors")["delta"]
    files = weights.export(row.tolist())
    if not all((folder / name).read_bytes() == v for name, v in files.items()):
        raise ValueError("Non-equivalent exports")
    return row


def matrix(model_dir):
    import hashlib

    name = "model.safetensors.index.json"
    index = model_dir / name
    pin = design.switch.PIN["files"]
    if design.digest(index.read_bytes()) != pin[name]:
        raise ValueError("Wrong index")
    shard = design.read(index)["weight_map"]["lm_head.weight"]
    with (model_dir / shard).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin[shard]:
            raise ValueError("Wrong head")
    head = torch.nn.Module()
    head.lm_head = torch.nn.Linear(
        design.WIDTH, design.VOCAB, bias=False, device="meta"
    )
    with safe_open(model_dir / shard, framework="pt", device="cpu") as f:
        w = f.get_tensor("lm_head.weight")
        if w.dtype != torch.bfloat16 or w.shape != head.lm_head.weight.shape:
            raise ValueError("Wrong matrix")
        head.lm_head.weight = torch.nn.Parameter(w, requires_grad=False)
    return head.eval()


def attach(head, folder):
    cfg = LoraConfig.from_pretrained(folder, local_files_only=True)
    model = inject_adapter_in_model(cfg, head)
    # Match the FP32 factors of PeftModel.from_pretrained on the full model.
    model.lm_head.lora_A.default.float()
    model.lm_head.lora_B.default.float()
    tensors = load_file(folder / "adapter_model.safetensors")
    state = {k.removeprefix("base_model.model."): v for k, v in tensors.items()}
    status = set_peft_model_state_dict(model, state)
    if status.unexpected_keys or any("lora_" in k for k in status.missing_keys):
        raise ValueError("Factors did not load")
    for layer, key in (
        (model.lm_head.lora_A.default, weights.A),
        (model.lm_head.lora_B.default, weights.B),
    ):
        if layer.weight.dtype != torch.float32 or not torch.equal(
            layer.weight, tensors[key]
        ):
            raise ValueError("Adapter factor changed precision")
    return model.eval()


def digest(y):
    return design.digest(y.float().contiguous().numpy().tobytes())


@torch.inference_mode()
def verify(head, folder, logs, data):
    row = read_weights(folder)
    wrapper = attach(head, folder)
    layer = wrapper.lm_head
    h = evidence.materialize(data)
    checked = []
    for features, r in zip(h.split(design.BATCH), logs, strict=True):
        x = features.unsqueeze(1)
        orig = layer.get_base_layer()(x)[:, 0].float()
        edited = layer(x)[:, 0].float()
        layer.enable_adapters(False)
        restored = layer(x)[:, 0].float()
        layer.enable_adapters(True)
        if digest(orig) != r["logits"] or not torch.equal(orig, restored):
            raise ValueError("Could not restore the full vocabulary scores")
        projected = orig.clone()
        projected[:, design.UNKNOWN] = ridge.adjust(
            features, orig[:, design.UNKNOWN], row
        )
        if not torch.equal(projected, edited):
            raise ValueError("Change outside the predicted row update")
        top = edited.argmax(-1).tolist()
        if top != ridge.choices(features, r["rows"], row):
            raise ValueError("Inconsistent choices")
        checked.append(
            {
                "base": digest(orig),
                "adapter": digest(edited),
                "disabled": digest(restored),
                "top": top,
            }
        )
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output file")
    torch.set_num_threads(14)
    logs, data, _ = evidence.source(args.run)
    start = time.monotonic()
    records = verify(matrix(args.model), args.adapter, logs, data)
    result = {"checks": records, "seconds": round(time.monotonic() - start, 3)}
    with args.output.open("xb") as f:
        f.write(weights.encode(result))
    print(
        "Verified", len(records), "full output batches in", result["seconds"], "seconds"
    )
