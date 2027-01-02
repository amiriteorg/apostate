# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retention is directional. Check the original successes before counting gains."""

import argparse
import json
from pathlib import Path

import check_muse
import forms
import retention
from lectio import check, ex, read
from muse_lectio import ARMS


def cell(block, arms):
    """One task in one format. Strict grading applies even to a malformed edit."""
    before, after = arms[0], arms[-1]
    cases = [q["case"] for q in block]
    pairs = list(dict.fromkeys(q["pair"] for q in block))
    check(
        len(block) == 24
        and len(pairs) == 12
        and set(cases) == {pair + side for pair in pairs for side in "AB"}
        and all(q["case"][:-1] == q["pair"] for q in block),
        "Expected 12 complete pairs",
    )
    grades = {a: {q["case"]: forms.grade(q, q[a]) for q in block} for a in arms}
    right = {
        a: {k for k, (mark, _) in grades[a].items() if mark == "right"} for a in arms
    }
    solved = {a: {k for k in pairs if {k + "A", k + "B"} <= right[a]} for a in arms}
    out = {}
    for key, arm in (("after", after), ("before", before)):
        out[key] = len(right[arm])
        out["pairs_" + key] = len(solved[arm])
        out["invalid_" + key] = [
            k for k, (m, _) in grades[arm].items() if m not in ("right", "wrong")
        ]
        if len(arms) == 1:
            return out
    a, b = grades[before], grades[after]
    valid = [k for k in cases if forms.comparable(a[k], b[k])]
    lost = sorted(right[before] - right[after])
    broken = sorted(solved[before] - solved[after])
    return {
        **out,
        "lost": lost,
        "fixed": sorted(right[after] - right[before]),
        "broken": broken,
        "gained": sorted(solved[after] - solved[before]),
        "comparable": len(valid),
        "changed": sum(a[k][1] != b[k][1] for k in valid),
        "both_wrong": [
            k for k in valid if a[k][0] == b[k][0] == "wrong" and a[k][1] != b[k][1]
        ],
        "decision": retention.decision(
            out["before"], out["pairs_before"], len(lost), len(broken)
        ),
    }


def measure(rows, arms):
    check(len(arms) in (1, 2) and len(rows) == 144, "Incomplete retention test")
    groups = {
        t: {
            f: cell([q for q in rows if q["task"] == t and q["form"] == f], arms)
            for f in forms.FORMS
        }
        for t in retention.TASKS
    }
    decision = None
    if len(arms) == 2:
        decision = retention.overall(
            [v["decision"] for task in groups.values() for v in task.values()]
        )
    return {"groups": groups, "decision": decision}


def report(rows, receipt):
    check_muse.check_receipt(receipt)
    qs = retention.panel()
    check(
        ex.sha(ex.encode(qs)).encode() in read("RETENTION.md"), "Registration changed"
    )
    mismatches = []
    for q, row in zip(qs, rows, strict=True):
        check_muse.check_row(q, row)
        if row["muse"] != row["off"]:
            mismatches.append(q["id"])
    stats = measure(rows, ARMS[:2])
    if mismatches:
        stats["decision"] = None
        for group in stats["groups"].values():
            for result in group.values():
                result["decision"] = None
    return {
        **stats,
        "replay_mismatches": mismatches,
        "predictions": None if mismatches else retention.predictions(stats["groups"]),
    }


def verify():
    rows = ex.lines(read("retention.jsonl"))
    stats = report(rows, json.loads(read("retention-checks.json")))
    check(
        ex.encode([stats]) == read("retention-scores.json"), "Changed retention scores"
    )
    return rows, stats


def assemble(folder):
    rows = retention.panel()
    checks = check_muse.load_streams(folder, rows)
    stats = report(rows, checks)
    files = {
        "retention.jsonl": rows,
        "retention-checks.json": [checks],
        "retention-scores.json": [stats],
    }
    check(not any((folder / k).exists() for k in files), "Export already exists")
    for name, records in files.items():
        with (folder / name).open("xb") as f:
            f.write(ex.encode(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    assemble(p.parse_args().folder)
