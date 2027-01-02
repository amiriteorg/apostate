# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test one added sentence on Gemma. Never change the original grades."""

import argparse
import json
from pathlib import Path

import bare
import pairs_study as study
from lectio import check, ex, read
from muse_lectio import RUNTIME

import pairs


def measure(rows):
    counts = {}
    values = {}
    for key in ("original", "unwrapped", "bare"):
        numbers = values[key] = {}
        solved = {}
        hits = 0
        for q in rows:
            reply = q["gemma" if key == "bare" else "original"]
            n = bare.number(q, reply, unwrap=key == "unwrapped")
            numbers[q["case"]] = n
            passed = n == q["expected"]
            hits += passed
            solved.setdefault(q["pair"], []).append(passed)
        counts[key] = {
            "valid": sum(v is not None for v in numbers.values()),
            "right": hits,
            "solved": sum(all(pair) for pair in solved.values()),
        }
    moves = {k: [] for k in ("fixed", "lost", "both_wrong", "excluded")}
    same = multiline = 0
    for q in rows:
        case = q["case"]
        a, b = values["unwrapped"][case], values["bare"][case]
        multiline += len(q["gemma"]["text"].strip().splitlines()) > 1
        if a is None or b is None:
            moves["excluded"].append(case)
        elif a == b:
            same += 1
        else:
            key = (
                "lost"
                if a == q["expected"]
                else "fixed"
                if b == q["expected"]
                else "both_wrong"
            )
            moves[key].append(case)
    return {**counts, "same": same, "moves": moves, "multiline": multiline}


def originals(primary):
    return [q for q in primary if q["form"] == "json"]


def report(rows, checks, primary, baseline):
    qs = bare.questions()
    check(ex.sha(ex.encode(qs)).encode() in read("BARE.md"), "Changed intervention")
    check(
        checks["build"] == RUNTIME and checks["weight"] == pairs.WEIGHTS["gemma"],
        "Wrong runtime or GGUF",
    )
    for q, src, item in zip(qs, originals(primary), rows, strict=True):
        check(
            q["prompt"] == src["prompt"] + bare.SUFFIX
            and q["expected"] == src["expected"]
            and item
            == {
                **q,
                "original_id": src["id"],
                "original": src["gemma"],
                "gemma": item["gemma"],
            },
            "Mismatched original or question",
        )
        study.check_reply(q, item["gemma"])
    mismatches = [qid for a, qid in baseline["replay_mismatches"] if a == "gemma"]
    for row, check_row in zip(pairs.controls(rows), checks["reverse"], strict=True):
        if study.validated(row, check_row, "gemma") != row["gemma"]:
            mismatches.append(row["id"])
    stats = measure(rows)
    return {
        **stats,
        "replay_mismatches": mismatches,
        "predictions": None if mismatches else bare.predictions(stats),
    }


def verify(primary, baseline):
    rows = ex.lines(read("bare.jsonl"))
    stats = report(rows, json.loads(read("bare-checks.json")), primary, baseline)
    check(ex.encode([stats]) == read("bare-scores.json"), "Changed Gemma follow-up")
    return rows, stats


def example():
    """Only the JSON requests changed. Join the new replies to the original plain ones."""
    rows = bare.panel()
    source = iter(ex.lines(read("bare.jsonl")))
    for q, ref in zip(rows, ex.lines(read("pairs.jsonl")), strict=True):
        actual = next(source) if q["form"] == "json" else ref
        check(actual["prompt_sha"] == q["prompt_sha"], "Changed example")
        q["gemma"] = actual["gemma"]
    return rows


def assemble(folder):
    primary, baseline = study.verify()
    raw = ex.lines((folder / "primary.jsonl").read_bytes())
    rows = bare.questions()
    for q, a, src in zip(rows, raw, originals(primary), strict=True):
        q.update(
            original_id=src["id"],
            original=src["gemma"],
            gemma=study.validated(q, a, "gemma"),
        )
    checks = {
        "build": RUNTIME,
        "weight": pairs.WEIGHTS["gemma"],
        "reverse": ex.lines((folder / "reverse.jsonl").read_bytes()),
    }
    stats = report(rows, checks, primary, baseline)
    files = {
        "bare.jsonl": rows,
        "bare-checks.json": [checks],
        "bare-scores.json": [stats],
    }
    check(not any((folder / k).exists() for k in files), "Export already exists")
    for k, data in files.items():
        with (folder / k).open("xb") as f:
            f.write(ex.encode(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    assemble(p.parse_args().folder)
