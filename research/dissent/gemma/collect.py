# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the frozen Dissent pilot on an existing, verified Gemma snapshot."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import engine
import study


def run(model, tok, out, setup, warm, seconds):
    import torch
    import transformers

    identity = {
        "study": study.fingerprint(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "precision": str(model.dtype),
        "threads": torch.get_num_threads(),
    }
    if warm[0]["text"].strip() != "GREEN" or not warm[0]["stop"]:
        raise ValueError("Check the warm-up")
    mode = "x"
    batches = []
    if out.exists():
        header, *batches = map(json.loads, out.read_bytes().splitlines())
        if header != identity or [b["arm"] for b in batches] != list(
            study.ARMS[: len(batches)]
        ):
            raise ValueError("Different run or incorrect order")
        if any(
            [r["key"] for r in b["rows"]] != [c["key"] for c in study.cases()]
            for b in batches
        ) or not out.read_bytes().endswith(b"\n"):
            raise ValueError("Partial batch")
        mode = "a"
    with out.open(mode, encoding="utf-8", newline="\n") as f:
        if mode == "x":
            print(json.dumps(identity), file=f, flush=True)
        for arm in study.ARMS[len(batches) :]:
            print("Starting", arm, flush=True)
            data, elapsed = engine.generate(model, tok, study.prompts(arm), study.LIMIT)
            rows = [
                {"key": c["key"], **r} for c, r in zip(study.cases(), data, strict=True)
            ]
            record = {
                "arm": arm,
                "rows": rows,
                "setup_s": setup,
                "warm": warm[0],
                "warm_s": seconds,
                "seconds": elapsed,
                "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            print(json.dumps(record, separators=(",", ":")), file=f, flush=True)
            os.fsync(f.fileno())
            print("Saved", len(rows), "replies in", elapsed, "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists() and len(a.out.read_bytes().splitlines()) >= 3:
        p.error("Output already present. Check it before starting a fresh run.")
    start = time.monotonic()
    model, tok = engine.load(a.checkpoint)
    setup = round(time.monotonic() - start, 3)
    warm, seconds = engine.generate(
        model, tok, ["Reply with the single word GREEN. Do not explain."], 8
    )
    run(model, tok, a.out, setup, warm, seconds)
