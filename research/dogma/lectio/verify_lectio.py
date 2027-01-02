# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct every batch from the published answers, then verify every grade."""

import argparse
import json
from pathlib import Path

import lectio as l
import score_lectio as score
from lectio import check, ex, job

# isort: split
import check_exam


def build(batches, pieces):
    ref, qs, ids, refs = l.fixed()
    check(set(batches) == set(l.ORDER), "Expected nine new batches")
    check(
        all(pieces[str(t)] == d for t, d in zip(ref["digits"], ex.DIGITS, strict=True)),
        "Wrong digit IDs",
    )
    receipts = {key: l.packet(key, rows)["sha"] for key, rows in batches.items()}
    for key, rows in [*refs.items(), *batches.items()]:
        job.verify(rows, qs[l.label(key)], ids[l.label(key)])
        for row in rows:
            check_exam.validate(row, ref, pieces)
    controls = []
    for key in l.REPLAYS:
        for old, row in zip(refs[key], batches[key], strict=True):
            diff = ",".join(f for f in job.RAW if old[f] != row[f])
            controls.append(
                {"batch": key, **row, "matched": not diff, "differences": diff}
            )
    # For replays keep the preregistered reference in the study, even on a mismatch.
    all_rows = {**batches, **refs}
    records = []
    for group in qs.values():
        for i, q in enumerate(group):
            r = q.copy()
            for arm in l.ARMS:
                key = f"{q['seed']}-{arm}-{q['reading']}"
                answer = all_rows[key][i]
                r[arm] = {**answer, **score.grade(q, answer), "reused": key in refs}
            records.append(r)
    report = score.study(records, controls)
    data = {
        "results.jsonl": ex.encode(records),
        "controls.jsonl": ex.encode(controls),
        "scores.json": ex.encode([report]),
        "evidence.json": ex.encode([{"receipts": receipts, "pieces": pieces}]),
    }
    return data, report


def restore(records, controls):
    # Preserve the collector's key order for byte-exact receipt checks.
    batches = {key: [] for key in l.ORDER}

    def raw(row):
        return {k: v for k, v in row.items() if k in job.RAW}

    for r in records:
        for arm in l.ARMS:
            key = f"{r['seed']}-{arm}-{r['reading']}"
            if key not in l.OLD:
                batches[key].append(raw(r[arm]))
    for r in controls:
        batches[r["batch"]].append(raw(r))
    return batches


def verify():
    batches = restore(
        ex.lines(l.read("results.jsonl")), ex.lines(l.read("controls.jsonl"))
    )
    data, report = build(batches, json.loads(l.read("evidence.json"))["pieces"])
    for f, b in data.items():
        check(l.read(f) == b, "Changed evidence in " + f)
    return report


def collect(folder, out, tokenizer):
    ref, qs, ids, refs = l.fixed()
    batches = {k: l.saved(folder, k, qs, ids) for k in l.ORDER}
    pieces = check_exam.token_map(ref, [*refs.values(), *batches.values()], tokenizer)
    data, report = build(batches, pieces)
    check_exam.save(data, out)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", nargs=2, type=Path, metavar=("BATCHES", "OUT"))
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            collect(*args.collect, args.tokenizer) if args.collect else verify(),
            indent=2,
        )
    )
