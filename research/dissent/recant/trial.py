# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the pinned Gemma benchmark on the local CPU with resumable batches."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cases
import pilot
import study


def groups():
    rows = list(cases.items("test"))
    for arm in study.ARMS:
        for i in range(0, len(rows), 24):
            yield arm, rows[i : i + 24]
    for arm in ("stock", "guided"):
        yield arm, study.ordinary()


def identity():
    files = [
        "cases.py",
        "pilot.py",
        "study.py",
        "trial.py",
        "test.json",
        "ordinary.json",
        "PROTOCOL.md",
        "../gemma/engine.py",
        "../gemma/pin.json",
    ]
    return {
        "model": cases.BASE["repo"],
        "revision": cases.BASE["revision"],
        "files": {n: pilot.digest((cases.HERE / n).read_bytes()) for n in files},
    }


def task(arm, group):
    prompts = [study.variant(r, arm) for r in group]
    return {
        "arm": arm,
        "keys": [r["key"] for r in group],
        "sha256": pilot.digest(json.dumps(prompts).encode()),
    }, prompts


def run_batch(model, tok, texts, ids):
    import resource

    import torch

    start = time.monotonic()
    with torch.inference_mode():
        x = pilot.batch(tok, texts)
        logits = (
            model(**x, use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
            .contiguous()
        )
        if (
            logits.shape != (len(texts), model.config.get_text_config().vocab_size)
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("Check model outputs")
        return {
            "top": logits.argmax(-1).tolist(),
            "scores": logits[:, ids].tolist(),
            "inputs": x.attention_mask.sum(1).tolist(),
            "logits": pilot.digest(logits.numpy().tobytes()),
            "seconds": round(time.monotonic() - start, 3),
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }


def checkpoint(path, meta, tasks):
    if not path.exists():
        return []
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError("Incomplete checkpoint line")
    saved, *rows = map(json.loads, raw.splitlines())
    if meta != saved or len(rows) > len(tasks):
        raise ValueError("Different checkpoint")
    for row, (expected, texts) in zip(rows, tasks, strict=False):
        if any(row[k] != v for k, v in expected.items()) or any(
            len(row[k]) != len(texts) for k in ("scores", "top", "inputs")
        ):
            raise ValueError("Wrong batch or length")
    return rows


def append(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as f:
        print(json.dumps(row), file=f, flush=True)
        os.fsync(f.fileno())


def run(folder, path):
    import torch
    import transformers

    sys.path.insert(0, str(cases.GEMMA))
    import engine

    if str(torch.__version__) != "2.16.0+cpu" or transformers.__version__ != "5.27.1":
        raise ValueError("Use the pinned environment")
    meta = identity()
    tasks = [task(*g) for g in groups()]
    prior = checkpoint(path, meta, tasks)
    if len(prior) == len(tasks):
        print("Already complete")
        return
    before = time.monotonic()
    model, tok = engine.load(folder)
    pilot.validate(tok)
    load = round(time.monotonic() - before, 3)
    print("Load", load, flush=True)
    if not path.exists():
        with path.open("x") as f:
            print(json.dumps(meta), file=f)
    for i, (job, texts) in enumerate(tasks[len(prior) :], len(prior) + 1):
        row = run_batch(model, tok, texts, cases.TOKEN_IDS)
        append(path, {**job, "load": load, **row})
        print(
            i,
            len(tasks),
            job["arm"],
            job["keys"][0],
            row["seconds"],
            "s",
            row["peak_kib"],
            "KiB",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.model, a.output)
