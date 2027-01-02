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

import pairs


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


def matched(block, baseline, group):
    """Compare losses only where the same question started right in both formats."""
    stems = {}
    right = {f: set() for f in forms.FORMS}
    for q in block:
        key, fmt = q["case"], q["form"]
        stem, end = q["prompt"].rsplit("\n", 1)
        identity = (stem, q["expected"])
        check(
            stems.setdefault(key, identity) == identity and end == forms.FORMS[fmt],
            "Formats must ask the same question",
        )
        if forms.grade(q, q[baseline])[0] == "right":
            right[fmt].add(key)
    check(len(stems) == 24, "Mismatched question IDs across formats")
    eligible = right["plain"] & right["json"]
    out = {"eligible": sorted(eligible)}
    if "lost" in group["plain"]:
        plain = eligible.intersection(group["plain"]["lost"])
        obj = eligible.intersection(group["json"]["lost"])
        out.update(
            kept=sorted(eligible - plain - obj),
            lost_plain=sorted(plain - obj),
            lost_json=sorted(obj - plain),
            lost_both=sorted(plain & obj),
        )
    return out


def winners(rows, arms):
    """Exploratory only. A winner is never the requested second or fourth bib."""
    labels = ("after",) if len(arms) == 1 else ("before", "after")
    result = {f: {label: [] for label in labels} for f in forms.FORMS}
    for q in rows:
        if q["task"] == "race":
            first = pairs.finish_order(q["prompt"])[0]
            for label, arm in zip(labels, arms, strict=True):
                if forms.grade(q, q[arm]) == ("wrong", first):
                    result[q["form"]][label].append(q["case"])
    return result


def measure(rows, arms):
    check(len(arms) in (1, 2) and len(rows) == 144, "Incomplete retention test")
    groups, matches = {}, {}
    for task in retention.TASKS:
        block = [q for q in rows if q["task"] == task]
        groups[task] = {
            f: cell([q for q in block if q["form"] == f], arms) for f in forms.FORMS
        }
        matches[task] = matched(block, arms[0], groups[task])
    decision = None
    if len(arms) == 2:
        decision = retention.overall(
            [v["decision"] for task in groups.values() for v in task.values()]
        )
    return {
        "groups": groups,
        "decision": decision,
        "matched": matches,
        "winner": winners(rows, arms),
    }


def report(rows, receipt, seed=retention.SEED):
    check_muse.check_receipt(receipt)
    qs = retention.registered(seed)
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
    stats["replay_mismatches"] = mismatches
    stats["predictions"] = (
        None if mismatches else retention.predictions(stats["groups"])
    )
    if seed == retention.REPLICATION:
        stats["replication_predictions"] = (
            None if mismatches else retention.replication_predictions(stats["groups"])
        )
    return stats


def stored(stats, seed):
    # Keep the original published scores byte-identical. Derive the new breakdown
    # for sample 111 from its replies whenever the kit opens them.
    if seed == retention.SEED:
        return {k: v for k, v in stats.items() if k not in ("matched", "winner")}
    return stats


def verify(seed=retention.SEED):
    name = retention.STUDIES[seed]
    rows = ex.lines(read(name + ".jsonl"))
    stats = report(rows, json.loads(read(name + "-checks.json")), seed)
    check(
        ex.encode([stored(stats, seed)]) == read(name + "-scores.json"),
        "Changed retention scores",
    )
    return rows, stats


def assemble(folder, seed=retention.SEED):
    rows = retention.registered(seed)
    name = retention.STUDIES[seed]
    checks = check_muse.load_streams(folder, rows)
    stats = report(rows, checks, seed)
    files = {
        name + ".jsonl": rows,
        name + "-checks.json": [checks],
        name + "-scores.json": [stored(stats, seed)],
    }
    check(not any((folder / k).exists() for k in files), "Export already exists")
    for name, records in files.items():
        with (folder / name).open("xb") as f:
            f.write(ex.encode(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--seed", type=int, choices=tuple(retention.STUDIES), default=retention.SEED
    )
    args = p.parse_args()
    assemble(args.folder, args.seed)
