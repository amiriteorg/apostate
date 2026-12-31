# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the secondary comparison on the pinned Qwen3 8B checkpoint."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from study import HERE, LIMIT, fingerprint, questions

FORGE = HERE.parent / "forge"
BATCH = 20
THREADS = 14
PIN = json.loads((FORGE / "pins.json").read_bytes())["q8"]
EDIT = json.loads((FORGE / "q8/fit.json").read_bytes())["files"]


def header(arm):
    return {
        "model": PIN["repo"],
        "revision": PIN["revision"],
        "arm": arm,
        "adapter": {} if arm == "base" else EDIT,
        "batch_size": BATCH,
        "threads": THREADS,
        "files": fingerprint(),
    }


def run(model, tokenizer, arm, output, generate):
    tasks = list(questions())
    final = output / f"{arm}.json"
    meta = header(arm)
    partial = output / f"{arm}.jsonl"
    batches = []
    if partial.exists():
        first, *lines = partial.read_text().splitlines()
        batches = [json.loads(line) for line in lines]
        if json.loads(first) != meta:
            raise ValueError("This checkpoint belongs to a different experiment")
    rows = [row for batch in batches for row in batch["rows"]]
    if any(len(b["rows"]) != BATCH for b in batches) or [r["key"] for r in rows] != [
        k for k, _ in tasks[: len(rows)]
    ]:
        raise ValueError("Unexpected checkpoint rows")
    if final.exists():
        saved = json.loads(final.read_bytes())
        if saved != {
            **meta,
            "rows": rows,
            "batch_ms": [b["ms"] for b in batches],
        } or len(rows) != len(tasks):
            raise ValueError("Final output differs from checkpoint")
        return rows
    with partial.open("a" if partial.exists() else "x") as log:
        if not log.tell():
            print(json.dumps(meta), file=log, flush=True)
        for start in range(len(rows), len(tasks), BATCH):
            keys, prompts = zip(*tasks[start : start + BATCH], strict=True)
            clock = time.monotonic()
            answers = generate(model, tokenizer, list(prompts), LIMIT)
            elapsed = round(1000 * (time.monotonic() - clock), 3)
            batch = {
                "ms": elapsed,
                "rows": [{"key": k, **a} for k, a in zip(keys, answers, strict=True)],
            }
            print(json.dumps(batch), file=log, flush=True)
            os.fsync(log.fileno())
            batches.append(batch)
            rows.extend(batch["rows"])
            print(arm, len(rows), elapsed, "ms", flush=True)
    with final.open("x") as f:
        print(
            json.dumps(
                {**meta, "rows": rows, "batch_ms": [b["ms"] for b in batches]},
                separators=(",", ":"),
            ),
            file=f,
        )
    return rows


def collect(folder, output):
    import resource

    from peft import PeftModel

    sys.path.insert(0, str(FORGE))
    from forge import check, free, generate

    if output.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Use an output folder outside the checkpoint")
    output.mkdir(exist_ok=True)
    adapter = FORGE / "q8"
    check.adapter_hash(adapter)
    start = time.monotonic()
    model, tok = free.setup(folder, THREADS, PIN)
    print("Verified and loaded", round(time.monotonic() - start, 1), "s", flush=True)
    base = run(model, tok, "base", output, generate)
    wrapped = PeftModel.from_pretrained(
        model, adapter, is_trainable=False, local_files_only=True
    ).eval()
    run(wrapped, tok, "adapter", output, generate)
    with wrapped.disable_adapter():
        restored = run(wrapped, tok, "restored", output, generate)
    print("Peak RSS (Linux KiB)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if base != restored:
        raise ValueError("Disabling the adapter did not restore all responses")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    collect(args.checkpoint, args.output)
