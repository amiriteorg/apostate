# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mechanical control. Does disabling a random Schism adapter restore the logits?"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import engine

HERE = engine.HERE
FORGE = HERE.parents[1] / "forge"
QUESTIONS = ["Which weekday follows Monday?", "Name the largest ocean on Earth."]
SEED = 73
STRENGTH = 0.6
PIN = json.loads((HERE / "pin.json").read_bytes())


def identity():
    return {
        "base": PIN["repo"],
        "revision": PIN["revision"],
        "seed": SEED,
        "strength": STRENGTH,
        "prompts": QUESTIONS,
        "direction": "random unit vector",
        "dtype": "bfloat16",
    }


def projections():
    table = json.loads((FORGE / "frontier.json").read_bytes())
    match = next(
        row
        for row in table
        if row["repo"] == PIN["repo"] and row["revision"] == PIN["revision"]
    )
    return {
        r["tensor"].removesuffix(".weight"): tuple(r["shape"])
        for r in match["candidates"]
    }


def measure(folder):
    import resource

    import torch

    sys.path.insert(0, str(FORGE))
    import forge

    start = time.monotonic()
    model, tok = engine.load(folder)
    targets = projections()
    if len(targets) != 120 or forge.adapter_targets(model.config.to_dict()) != sorted(
        targets
    ):
        raise ValueError("Text target list differs from the original shard headers")
    for name, shape in targets.items():
        w = model.get_submodule(name).weight
        if w.dtype != torch.bfloat16 or tuple(w.shape) != shape:
            raise ValueError("Different text projection")
    batch = forge.free.batch(tok, QUESTIONS)

    def forward(module):
        with torch.inference_mode():
            result = (
                module(**batch, use_cache=False, logits_to_keep=1)
                .logits[:, -1, :]
                .float()
                .contiguous()
            )
        if result.shape != (len(QUESTIONS), 262144) or not torch.isfinite(result).all():
            raise ValueError("Invalid next-token distribution")
        return result

    def snapshot(out):
        return {
            "sha256": hashlib.sha256(out.numpy().tobytes()).hexdigest(),
            "top_ids": out.argmax(-1).tolist(),
        }

    original = forward(model)
    print("Original logits collected", flush=True)
    d = torch.randn(5376, generator=torch.Generator().manual_seed(SEED))
    wrapped = forge.attach(model, d / d.norm(), STRENGTH)
    modified = {
        name
        for name, mod in wrapped.get_base_model().named_modules()
        if hasattr(mod, "lora_A")
    }
    if modified != set(targets):
        raise ValueError("Unexpected adapter sites")
    print("Adapter active on", len(modified), "text projections", flush=True)
    active = forward(wrapped)
    with wrapped.disable_adapter():
        restored = forward(wrapped)
    again = forward(wrapped)
    if not torch.equal(original, restored) or not torch.equal(active, again):
        raise ValueError("Adapter switch changed the replayed logits")
    return {
        **identity(),
        "sites": len(modified),
        "scores": original.numel(),
        "original": snapshot(original),
        "active": snapshot(active),
        "disabled": snapshot(restored),
        "reactivated": snapshot(again),
        "changed": [int((a != b).sum()) for a, b in zip(original, active, strict=True)],
        "max_difference": float((original - active).abs().max()),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "seconds": round(time.monotonic() - start, 3),
    }


def check(result):
    if any(result.get(k) != v for k, v in identity().items()):
        raise ValueError("Different mechanical control")
    if (
        result["sites"] != len(projections())
        or result["sites"] != 120
        or result["scores"] != len(QUESTIONS) * 262144
    ):
        raise ValueError("Check probe coverage")
    for field in ("original", "active", "disabled", "reactivated"):
        row = result[field]
        if (
            len(bytes.fromhex(row["sha256"])) != 32
            or len(row["top_ids"]) != len(QUESTIONS)
            or not all(0 <= i < 262144 for i in row["top_ids"])
        ):
            raise ValueError("Malformed observation")
    if (
        len(result["changed"]) != len(QUESTIONS)
        or not all(0 < n <= 262144 for n in result["changed"])
        or not math.isfinite(result["max_difference"])
        or result["max_difference"] <= 0
        or result["original"]["sha256"] == result["active"]["sha256"]
    ):
        raise ValueError("The random control needs a measurable effect on both prompts")
    if (
        result["original"] != result["disabled"]
        or result["active"] != result["reactivated"]
    ):
        raise ValueError("The restored or reactivated scores do not match")
    print(
        "Checked the saved digests for both states across",
        result["scores"],
        "next-token scores per state",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.model:
        if not a.out or a.out.exists():
            p.error("Supply a fresh --out")
        result = measure(a.model)
        with a.out.open("x") as f:
            print(json.dumps(result, indent=2), file=f)
    else:
        result = json.loads((a.out or HERE / "probe.json").read_bytes())
    check(result)
