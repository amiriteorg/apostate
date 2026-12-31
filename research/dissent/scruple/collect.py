# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect Qwen head inputs in resumable batches. Local model files only."""

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import design
import pilot
from design import BATCH, HERE, IDS, UNKNOWN, VOCAB, WIDTH, digest, switch


def pin():
    files = [
        "PROTOCOL.md",
        "design.py",
        "ridge.py",
        "collect.py",
        "records.json",
        "controls.json",
        "../recant/study.py",
        "../recant/cases.py",
        "../recant/pilot.py",
        "../recant/switch.py",
        "../../free/free.py",
        "../../forge/q27/source.json",
    ]
    return {f: digest((HERE / f).read_bytes()) for f in files}


def setup(model_dir):
    import torch
    import transformers

    sys.path.insert(0, str(switch.FORGE))
    import forge

    if (str(torch.__version__), transformers.__version__) != ("2.16.0+cpu", "5.27.1"):
        raise ValueError("Check dependencies")
    model, tok = forge.free.setup(model_dir, 14, switch.PIN)
    if [tok.encode(t, add_special_tokens=False) for t in design.cases.OPTIONS] != [
        [v] for v in IDS
    ]:
        raise ValueError("Changed tokenizer")
    head = model.get_output_embeddings()
    if (
        head is not model.lm_head
        or head.weight.shape != (VOCAB, WIDTH)
        or head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
        or head.weight.dtype != torch.bfloat16
        or head.bias is not None
    ):
        raise ValueError("Expected the pinned untied Qwen output head")
    return model, tok


def forward(model, tok, prompts):
    import torch

    capture = []

    def record(module, args):
        capture.append(args[0][:, -1].detach().contiguous().clone())

    handle = model.get_output_embeddings().register_forward_pre_hook(record)
    try:
        with torch.inference_mode():
            x = pilot.batch(tok, prompts)
            y = (
                model(**x, use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .float()
                .contiguous()
            )
    finally:
        handle.remove()
    (h,) = capture
    if (
        h.dtype != torch.bfloat16
        or h.shape != (len(prompts), WIDTH)
        or y.shape != (len(prompts), VOCAB)
        or not torch.isfinite(y).all()
        or not torch.isfinite(h).all()
    ):
        raise ValueError("Invalid features or scores")
    return h, y, x.attention_mask.sum(1).tolist()


def rows(y):
    selected = y[:, IDS].tolist()
    top = y.argmax(-1).tolist()
    other = y.clone()
    other[:, UNKNOWN] = -float("inf")
    best, ids = other.max(-1)
    return [
        {"top": t, "scores": s, "best": b, "other": i}
        for t, s, b, i in zip(top, selected, best.tolist(), ids.tolist(), strict=True)
    ]


def hfbytes(h):
    import torch

    return h.contiguous().view(torch.uint8).numpy().tobytes()


def collect(folder, out):
    if sys.byteorder != "little":
        raise ValueError("Need little endian")
    out.mkdir(exist_ok=True, parents=True)
    jobs = list(design.jobs())
    header = {"revision": switch.PIN["revision"], "files": pin()}
    path = out / "run.jsonl"
    if path.exists():
        raw = path.read_bytes()
        if not raw.endswith(b"\n"):
            raise ValueError("Partial line in run")
        saved, *prior = map(json.loads, raw.splitlines())
        if saved != header or len(prior) > len(jobs):
            raise ValueError("Different run")
        for i, r in enumerate(prior):
            data = (out / f"{i:02}.bf16").read_bytes()
            if (
                r["job"] != jobs[i][0]
                or len(r["rows"]) != BATCH
                or digest(data) != r["features"]
                or len(data) != BATCH * WIDTH * 2
            ):
                raise ValueError("Changed checkpoint")
    else:
        if any(out.iterdir()):
            raise ValueError("Use an empty folder")
        with path.open("x") as f:
            print(json.dumps(header), file=f)
        prior = []
    if len(prior) == len(jobs):
        print("Already complete")
        return
    start = time.monotonic()
    model, tok = setup(folder)
    load = round(time.monotonic() - start, 3)
    print("Loaded", load, flush=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for i in range(len(prior), len(jobs)):
            job, texts = jobs[i]
            start = time.monotonic()
            h, y, sizes = forward(model, tok, texts)
            elapsed = round(time.monotonic() - start, 3)
            block = hfbytes(h)
            info = {
                "job": job,
                "rows": rows(y),
                "logits": digest(y.numpy().tobytes()),
                "inputs": sizes,
                "features": digest(block),
                "seconds": elapsed,
                "load": load,
                "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            name = out / f"{i:02}.bf16"
            if name.exists() and name.read_bytes() != block:
                raise ValueError("Orphaned batch differs")
            if not name.exists():
                with name.open("xb") as dest:
                    dest.write(block)
                    dest.flush()
                    os.fsync(dest.fileno())
            print(json.dumps(info), file=f, flush=True)
            os.fsync(f.fileno())
            print(
                i + 1,
                len(jobs),
                job["arm"],
                job["keys"][0],
                elapsed,
                "seconds",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    collect(args.model, args.out)
