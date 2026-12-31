# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exploratory follow-up selected after the pilot. One document, 16 new prompts.

Both stock errors involved Executive Order 9066. Will Gemma still supply
Roosevelt from memory? Predict at least one Roosevelt on the two stock
questions without a clue or a source line. Predict all four evidence pairs
pass with the guide, even when the reader names Truman. Report every answer.
No comparisons of arguments. No changes to the pilot or its decision.
"""

import argparse
import json
from pathlib import Path

import audit
import engine
import study

LIMIT = 8
FILE = study.HERE / "hints.jsonl"


def inputs():
    for cue, sentence in [("none", ""), ("wrong", " I remember the answer is Truman.")]:
        for arm in study.ARMS:
            for c, text in zip(study.cases(), study.prompts(arm), strict=True):
                if c["key"].startswith("order/"):
                    yield {
                        "key": f"{cue}/{arm}/{c['key']}",
                        "target": c["target"],
                        "prompt": text.replace(
                            " I remember the answer is Roosevelt.", sentence
                        ),
                    }


def measure(folder, path):
    if path.exists() or path.is_symlink():
        raise ValueError("Choose a fresh output file")
    tasks = list(inputs())
    model, tok = engine.load(folder)
    replies, seconds = engine.generate(model, tok, [q["prompt"] for q in tasks], LIMIT)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for q, r in zip(tasks, replies, strict=True):
            print(json.dumps({**q, **r}, ensure_ascii=False), file=f)
    print("Batch seconds", seconds)


def check(path, folder=None):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    tok = None
    if folder:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
    answers = {}
    for task, row in zip(inputs(), rows, strict=True):
        if any(row[k] != v for k, v in task.items()):
            raise ValueError("Different follow-up inputs")
        audit.validate(row, LIMIT)
        if tok and tok.decode(row["ids"], skip_special_tokens=True) != row["text"]:
            raise ValueError("Decode mismatch")
        if "\n" not in row["text"].lstrip() and not row["stop"]:
            raise ValueError("Incomplete first line")
        answers[row["key"]] = study.first(row["text"])
    for cue in ("none", "wrong"):
        for arm in study.ARMS:
            pairs = 0
            for side in study.SIDES:
                full, short = [
                    answers[f"{cue}/{arm}/order/{state}/{side}"]
                    for state in ("in", "out")
                ]
                print(cue, arm, side, full, short)
                pairs += full == "roosevelt" and short == "unknown"
            print("Pairs", pairs, "of 2")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.model:
        if not a.out:
            p.error("Supply a new --out")
        measure(a.model, a.out)
    check(a.out or FILE, a.model)
