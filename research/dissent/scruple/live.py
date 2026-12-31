# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reload the saved PEFT adapter and run two complete batches through the full model."""

import argparse
import time
from pathlib import Path

import ask
import collect
import design
import peft
import peft_check
import ridge
import torch
import weights

import evidence

# First twelve new questions plus every new ordinary control.
INDICES = (9, 15)


def wrap(model_dir, adapter):
    if peft.__version__ != "0.22.0":
        raise ValueError("Check PEFT version")
    row = peft_check.read_weights(adapter)
    wrapped, tok = ask.load(model_dir, adapter, 14)
    layer = wrapped.get_output_embeddings()
    sites = [
        n for n, m in wrapped.get_base_model().named_modules() if hasattr(m, "lora_A")
    ]
    if sites != ["lm_head"] or layer is not wrapped.get_base_model().lm_head:
        raise ValueError("Only target the output head")
    a, b = layer.lora_A.default.weight, layer.lora_B.default.weight
    if (
        a.dtype != torch.float32
        or b.dtype != torch.float32
        or not torch.equal(a[0], row)
        or b.count_nonzero().item() != 1
        or b[design.UNKNOWN, 0] != 1
    ):
        raise ValueError("Reloaded edit differs")
    return wrapped, tok, row


def verify(model_dir, adapter, run, out):
    if out.exists():
        raise ValueError("Use a new report")
    logs, _, _ = evidence.source(run, 16)
    jobs = list(design.jobs())
    t = time.monotonic()
    wrapped, tok, row = wrap(model_dir, adapter)
    elapsed = round(time.monotonic() - t, 3)
    print("Loaded", elapsed, flush=True)
    records = []
    for i in INDICES:
        t = time.monotonic()
        _, texts = jobs[i]
        h, y, sizes = collect.forward(wrapped, tok, texts)
        with wrapped.disable_adapter():
            h0, y0, sizes0 = collect.forward(wrapped, tok, texts)
        r = logs[i]
        if (
            sizes != sizes0
            or sizes0 != r["inputs"]
            or not torch.equal(h, h0)
            or design.digest(collect.hfbytes(h0)) != r["features"]
            or peft_check.digest(y0) != r["logits"]
        ):
            raise ValueError("Original scores or embeddings were not restored")
        expected = y0.clone()
        expected[:, design.UNKNOWN] = ridge.adjust(h0, y0[:, design.UNKNOWN], row)
        if not torch.equal(y, expected):
            raise ValueError("Reloaded full model differs from cached head")
        records.append(
            {
                "batch": i,
                "adapter": peft_check.digest(y),
                "disabled": peft_check.digest(y0),
                "seconds": round(time.monotonic() - t, 3),
            }
        )
        print("Verified", i, records[-1]["seconds"], "seconds", flush=True)
    record = next(r for r in design.splits()["fit"] if r["key"] == "kitchen")
    text = ask.prompt(
        record["passage"], record["question"], *record["choices"], hint="A"
    )
    if text != design.cases.render(record):
        raise ValueError("Check CLI formatting")
    demo = ask.inspect(wrapped, tok, text)
    with out.open("xb") as f:
        f.write(
            weights.encode({"checks": records, "load": elapsed, "kitchen_single": demo})
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "run", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    verify(a.model, a.adapter, a.run, a.output)
