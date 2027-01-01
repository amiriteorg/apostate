# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode all output IDs with the pinned local tokenizer. No model weights loaded."""

import argparse
from pathlib import Path

import collect_local as c
import quotes
import records
import vulgate as v


def check(name, folder):
    from transformers import AutoTokenizer

    r = v.r
    pins, ref = records.checked(v.HERE)
    rows, _ = records.model(v.HERE, name, pins, ref)
    tokenizer = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    _, meta = c.prepare(name, tokenizer)
    r.require(r.digest(meta) == pins["models"][name]["inputs"], "Input mismatch")
    tag = "muse" if name == "interdict" else name
    c.c.STOPS[tag] = c.trial.infer.STOPS[name]
    outputs = []
    for i in range(len(v.BATCHES)):
        outputs += r.read(v.HERE / "data" / name / f"{i}.json")
    if name == "qwen":
        _, keys = quotes.prepare(tokenizer)
        base = v.HERE / "data" / "quotes"
        r.require(
            keys == r.read(base / "checks.json")["inputs"], "Check follow-up tokens"
        )
        _, extra = records.followup(v.HERE, rows)
        outputs += r.read(base / "replies.json")
        rows += extra
    for x, a in zip(rows, outputs, strict=True):
        decoded = c.c.visible(tag, tokenizer, x["id"], a["ids"])
        r.require({**decoded, "ids": a["ids"]} == a, "Changed reply " + x["id"])
    print(name, "verified", len(rows), "prompts and visible replies")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=v.MODELS)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    check(args.name, args.folder)
