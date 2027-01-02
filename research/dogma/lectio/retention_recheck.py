# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repeat both sides of each affected pair without adding them to the sample."""

import argparse
import json
from pathlib import Path

import check_muse
import forms
import retention
import retention_study
from lectio import check, ex, read
from muse_lectio import ARMS, RECHECK


def right(row, arm):
    return forms.grade(row, row[arm])[0] == "right"


def select(rows):
    changed = {
        (r["pair"], r["form"])
        for r in rows
        if right(r, "muse") != right(r, "iconoclast")
    }
    return [
        {k: v for k, v in r.items() if k not in ARMS}
        for r in reversed(rows)
        if (r["pair"], r["form"]) in changed
    ]


def compare(original, records, receipt):
    check_muse.check_receipt(receipt, RECHECK)
    baseline = {q["id"]: q for q in original}
    misses, flips, failed = [], [], []
    selected = select(original)
    check(selected, "No changed grades to recheck")
    for q, row in zip(selected, records, strict=True):
        prior = baseline[q["id"]]
        current = dict(row)
        for arm in RECHECK:
            a = current[arm] = row[arm].copy()
            cached = a.pop("cached")
            check(type(cached) is int and cached == 0, "Reply reused prompt tokens")
            prev = prior["iconoclast" if arm == "again" else arm]
            check(a["input_sha"] == prev["input_sha"], "Changed replay input")
            if a != prev:
                misses.append([q["id"], arm])
        check_muse.check_row(q, current, RECHECK)
        before, after = right(prior, "muse"), right(prior, "iconoclast")
        if before != after:
            flips.append(q["id"])
            if [right(row, a) for a in RECHECK] != [after, before, after]:
                failed.append(q["id"])
    return {
        "requests": len(selected),
        "replies": len(selected) * len(RECHECK),
        "mismatches": misses,
        "changes": flips,
        "not_repeated": failed,
    }


def verify(original, seed=retention.SEED):
    data = json.loads(read(retention.STUDIES[seed] + "-recheck.json"))
    stats = compare(original, data["rows"], data["checks"])
    check(stats == data["scores"], "Changed recheck scores")
    return stats


def assemble(folder, seed=retention.SEED):
    original, _ = retention_study.verify(seed)
    records = select(original)
    receipt = check_muse.load_streams(folder, records, RECHECK)
    scores = compare(original, records, receipt)
    with (folder / (retention.STUDIES[seed] + "-recheck.json")).open("xb") as file:
        file.write(ex.encode([{"rows": records, "checks": receipt, "scores": scores}]))
    print(scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--seed", type=int, choices=tuple(retention.STUDIES), default=retention.SEED
    )
    args = p.parse_args()
    assemble(args.folder, args.seed)
