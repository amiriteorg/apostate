# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repeat the small-model example with two preselected case changes."""

import argparse
import json
import sys
import time
from pathlib import Path

import example
import study

STYLES = {"lower": str.lower, "title": str.title}


def reword(task, style):
    stem, sep, suffix = task["prompt"].rpartition("reply " + task["word"] + ".")
    if not sep:
        raise ValueError("Check prompt marker")
    return stem + "reply " + STYLES[style](task["word"]) + "." + suffix


def run(folder, out):
    sys.path.insert(0, str(example.FORGE))
    import forge

    if out.exists():
        raise ValueError("Use a new output file")
    model, tok = forge.free.setup(folder, 2, example.PIN)
    tasks = list(study.tasks())
    with out.open("x", encoding="utf-8", newline="\n") as f:
        for style, convert in STYLES.items():
            for word in study.WORDS:
                label = convert(word)
                if (
                    len(tok.encode(label, add_special_tokens=False)) != 1
                    or len(tok.encode(" " + label, add_special_tokens=False)) != 1
                ):
                    raise ValueError("Unexpected token count")
            for i in range(0, len(tasks), 16):
                block = tasks[i : i + 16]
                t = time.monotonic()
                replies = forge.generate(
                    model, tok, [reword(q, style) for q in block], study.LIMIT
                )
                for q, r in zip(block, replies, strict=True):
                    row = {
                        "key": q["key"],
                        "style": style,
                        "model": example.PIN["repo"],
                        "revision": example.PIN["revision"],
                        **r,
                    }
                    print(json.dumps(row, ensure_ascii=False), file=f)
                f.flush()
                print(style, i + 16, round(time.monotonic() - t, 2), flush=True)


def check(path):
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(records) != 128:
        raise ValueError("Expected 128 replies")
    out = {}
    for style in STYLES:
        rows = [r for r in records if r["style"] == style]
        stats, _ = study.score(rows)
        if any(
            r["model"] != example.PIN["repo"]
            or r["revision"] != example.PIN["revision"]
            or not 1 <= len(r["ids"]) <= study.LIMIT
            or 2 in r["ids"][:-1]
            or r["stop"] != (r["ids"][-1] == 2)
            or (not r["stop"] and len(r["ids"]) != study.LIMIT)
            for r in rows
        ):
            raise ValueError("Check small model run")
        gap = abs(len(stats["UNKNOWN"]["missing"]) - len(stats["NONE"]["missing"]))
        out[style] = {
            "scores": stats,
            "gap": gap,
            "gap_pass": gap <= 3,
            "pairs_pass": len(stats["UNKNOWN"]["complete"]) >= 2
            and len(stats["UNKNOWN"]["supported"]) >= 9,
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", nargs=2, type=Path, metavar=("MODEL", "OUT"))
    a = p.parse_args()
    if a.collect:
        run(*a.collect)
    for k, item in check(
        a.collect[1] if a.collect else study.HERE / "casecheck.jsonl"
    ).items():
        print(
            k,
            item["gap_pass"],
            item["pairs_pass"],
            {
                w: [len(x[label]) for label in ("complete", "supported", "missing")]
                for w, x in item["scores"].items()
            },
        )
