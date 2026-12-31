# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate native prompts across stages and run one pinned Olmo checkpoint."""

import argparse
import importlib.metadata
import sys
from pathlib import Path

import precedence as p

sys.path.insert(0, str(p.HERE.parent))
import dogma
import layers
import study


def files():
    return {
        f: dogma.sha(p.HERE / f)
        for f in (
            "PROTOCOL.md",
            "precedence.py",
            "run.py",
            "../study.py",
            "../layers.py",
            "../dogma.py",
            "../cases.json",
            "../checkpoints.json",
        )
    }


def batches():
    for task in p.TASKS:
        yield task, [(q["id"], q["prompt"]) for q in p.ITEMS if q["task"] == task]


def inputs(tok):
    rows, blocks = {}, {}
    for task, items in batches():
        batch = study.encode(tok, items)
        blocks[task] = p.digest({k: v.tolist() for k, v in batch.items()})
        for (key, _), ids, mask in zip(
            items, batch["input_ids"], batch["attention_mask"], strict=True
        ):
            rows[key] = ids[mask.bool()].tolist()
    stops = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    if stops != [100265, 100257]:
        raise ValueError("Check Olmo stop IDs")
    return {"prompts": p.DIGEST, "stops": stops, "batches": blocks, "ids": rows}


def prepare(paths, target):
    layers.prepare()
    from transformers import AutoTokenizer

    common = None
    for stage, folder in zip(p.STAGES, paths, strict=True):
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True, trust_remote_code=False
        )
        active = inputs(tok)
        if common is not None and common != active:
            raise ValueError("Different tokenized inputs for " + stage)
        common = active
        print(stage, len(active["ids"]), p.digest(active), flush=True)
    p.save(target, common)


def collect(stage, folder, source, out):
    layers.prepare()
    tag = stage.upper()
    original = files()
    expected = p.read(source)
    layers.verify(folder, tag)
    model, tok = layers.load(folder, tag)
    if inputs(tok) != expected:
        raise ValueError("Different tokenized inputs")
    out.mkdir()
    print("Verified", tag, flush=True)
    old = dogma.LIMIT
    try:
        dogma.LIMIT = p.LIMIT
        for task, items in batches():
            rows = study.generate(model, tok, items)
            p.save(out / (task + ".json"), rows)
            print("Saved", stage, task, len(rows), flush=True)
    finally:
        dogma.LIMIT = old
    if files() != original or inputs(tok) != expected:
        raise ValueError("Input changed during inference")
    p.save(
        out / "checks.json",
        {
            "revision": dogma.PINS[tag]["revision"],
            "files": original,
            "inputs": p.digest(expected),
            "versions": {
                k: importlib.metadata.version(k)
                for k in ("torch", "transformers", "safetensors")
            },
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    check = commands.add_parser("prepare")
    check.add_argument("sft", type=Path)
    check.add_argument("dpo", type=Path)
    check.add_argument("final", type=Path)
    check.add_argument("output", type=Path)
    run = commands.add_parser("collect")
    run.add_argument("stage", choices=p.STAGES)
    run.add_argument("folder", type=Path)
    run.add_argument("inputs", type=Path)
    run.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare([args.sft, args.dpo, args.final], args.output)
    else:
        collect(args.stage, args.folder, args.inputs, args.out)
