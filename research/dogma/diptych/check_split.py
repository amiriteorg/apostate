# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild or replay the four conditions from complete generated replies."""

import argparse
import json
from pathlib import Path

import diptych as d
import score_split as score
from diptych import OUTPUT, POSITION, check, imp, job

# isort: split
from check_press import check_tokens


def reply(question, row, ref):
    # All registered outputs are single tokens followed by a stop. Fail closed if
    # a different tokenizer or answer requires a new token-to-text audit.
    pieces = {str(k): v for k, v in zip(ref["codes"], imp.c.CODES, strict=True)}
    check(set(row) == set(d.RAW), "Unexpected output fields")
    check(
        all(str(t) in pieces or t in ref["stops"] for t in row["ids"]),
        "Unrecognized token, review against the pinned tokenizer",
    )
    check_tokens(row, ref, pieces)
    return {**{k: row[k] for k in OUTPUT}, **imp.judge(question, row)}


def build(batches):
    protocol, qs, ids = d.fixed()
    check(set(batches) == set(d.JOBS), "Missing or extra batch")
    check(protocol["schedule"] == [list(x) for x in d.JOBS], "Changed schedule")
    ref = protocol["model"]
    old = d.prior()
    records = []
    controls = []
    receipts = {}
    for arm, k in d.JOBS:
        rows = batches[arm, k]
        job.verify(rows, qs[k], ids[k])
        receipts[f"{arm}-{k}"] = d.ticket(arm, k, rows)["sha"]
    for k in qs:
        group = {arm: batches[arm, k] for arm in d.ARMS if (arm, k) in batches}
        if k != d.FRESH:
            originals = [r for r in old if r["id"].startswith(k + "/")]
            check(
                [imp.public(x) for x in originals] == [imp.public(q) for q in qs[k]],
                "Original IDs or prompts",
            )
            for arm, source in (("base", "base"), ("full", "edit")):
                group[arm] = [d.raw(x, source) for x in originals]
                job.verify(group[arm], qs[k], ids[k])
        for i, q in enumerate(qs[k]):
            pos = {f: group["base"][i][f] for f in POSITION}
            answers = {a: reply(q, group[a][i], ref) for a in d.ARMS}
            item = {
                "panel": "fresh" if k == d.FRESH else "original",
                **q,
                **pos,
                **answers,
            }
            detail = score.detail(item)
            records.append({**item, "margins": None, "interaction": None, **detail})
    by_id = {r["id"]: r for r in records}
    for control, k in d.JOBS:
        if control not in d.CONTROLS:
            continue
        target = d.CONTROLS[control]
        for q, row in zip(qs[k], batches[control, k], strict=True):
            result = reply(q, row, ref)
            expected = by_id[q["id"]][target]
            changed = [f for f in OUTPUT if result[f] != expected[f]]
            controls.append(
                {
                    "phase": control,
                    "target": target,
                    **row,
                    "exact": not changed,
                    "differences": ",".join(changed),
                }
            )
    summary = score.score(records, controls)
    return {
        "results.jsonl": d.encode(records),
        "controls.jsonl": d.encode(controls),
        "receipts.json": d.encode([receipts]),
        "scores.json": d.encode([summary]),
        "example.jsonl": d.encode([score.labels(p) for p in records]),
    }, summary


def restore(records, controls):
    """Recover the original batches in their submitted order, without using grades."""
    batches = {t: [] for t in d.JOBS}
    for p in records:
        k = d.FRESH if p["panel"] == "fresh" else p["id"][:2]
        for arm in d.ARMS if k == d.FRESH else d.PARTS:
            batches[arm, k].append(d.raw(p, arm))
    for c in controls:
        batches[c["phase"], c["id"][:2]].append({k: c[k] for k in d.RAW})
    return batches


def verify():
    batches = restore(
        d.lines(d.read("results.jsonl")), d.lines(d.read("controls.jsonl"))
    )
    files, summary = build(batches)
    for name, value in files.items():
        check(d.read(name) == value, "Changed evidence or grades in " + name)
    return summary


def collect(folder, out):
    _, qs, ids = d.fixed()
    files, summary = build(
        {(arm, k): d.saved(folder, arm, k, qs[k], ids[k]) for arm, k in d.JOBS}
    )
    out.mkdir(parents=True, exist_ok=True)
    check(not any((out / f).exists() for f in files), "Choose an unused output folder")
    for f, b in files.items():
        with (out / f).open("xb") as dest:
            dest.write(b)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", nargs=2, type=Path, metavar=("BATCHES", "OUT"))
    a = cli.parse_args()
    print(json.dumps(collect(*a.collect) if a.collect else verify(), indent=2))
