# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconcile the archived pilot with three new passes and regrade every answer."""

import argparse
import json
import re
from pathlib import Path

import budget as b
import check_muse
import equations
import muse_lectio as m
from lectio import check, ex, read

PAIR = m.ARMS[:2]


def missing_line(q, reply):
    """Exploratory count. Apply the one-line equation test to Steps misses."""
    return q["mode"] == "steps" and equations.faithful({**q, "mode": "long"}, reply)


def repeat_only(q, arms):
    """Keep the exact equation fixed and check whether only the last line changed."""
    first, second = (q[a] for a in arms)
    if equations.faithful(q, second):
        first, second = second, first
    return (
        equations.faithful(q, first)
        and missing_line(q, second)
        and first["text"].strip().splitlines()[0] == second["text"].strip()
    )


def measure(rows, arms, *, replication=False):
    results = {}
    for task in ("balance",) if replication else b.TASKS:
        results[task] = {}
        for mode in ("long", "steps") if replication else b.MODES:
            group = [q for q in rows if q["task"] == task and q["mode"] == mode]
            check(len(group) == 20, "Incomplete condition")
            marks = {}
            cell = results[task][mode] = {}
            for arm in arms:
                marks[arm] = [b.grade(q, q[arm]) for q in group]
                cell[arm] = {
                    k: marks[arm].count(k) for k in ("right", "wrong", "format", "cut")
                }
                cell[arm]["only"] = sum(
                    q[arm]["finish"] == "stop"
                    and q[arm]["text"].strip() == q["expected"]
                    for q in group
                )
                if task == "balance":
                    cell[arm]["equation"] = sum(
                        equations.faithful(q, q[arm]) for q in group
                    )
                    if mode == "steps":
                        cell[arm]["missing_line"] = sum(
                            missing_line(q, q[arm]) for q in group
                        )
            if len(arms) == 2:
                a, z = (marks[arm] for arm in arms)
                cell["fixed"] = sum(
                    x != "right" and y == "right" for x, y in zip(a, z, strict=True)
                )
                cell["lost"] = sum(
                    x == "right" and y != "right" for x, y in zip(a, z, strict=True)
                )
                if task == "balance" and mode == "steps":
                    cell["repeat_only"] = [
                        i for i, q in enumerate(group) if repeat_only(q, arms)
                    ]
    return results


def pilot():
    return {
        r["id"] + "/short": r
        for r in ex.lines(read("muse.jsonl"))
        if r["reading"] == "whole"
    }


def report(rows, receipt, *, replication=False):
    check_muse.check_receipt(receipt)
    questions = equations.questions() if replication else b.panel()
    plan = read("EQUATIONS.md" if replication else "BUDGET.md")
    check(ex.sha(ex.encode(questions)).encode() in plan, "Registration mismatch")
    if not replication:
        check(ex.sha(read("muse.jsonl")).encode() in plan, "Changed pilot data")
    old = pilot()
    short = {}
    mismatches = {"replay": [], "prefix": []}
    for q, r in zip(questions, rows, strict=True):
        key = q["id"]
        q["reused"] = b.reused(q)
        check(
            set(r) == set(q) | set(m.ARMS) and all(q[k] == r[k] for k in q),
            "Changed case " + key,
        )
        if q["reused"]:
            check(
                old[key]["prompt"] == q["prompt"]
                and all(old[key][a] == r[a] for a in m.ARMS),
                "Changed pilot reply",
            )
        if r["muse"] != r["off"]:
            mismatches["replay"].append(key)
        case = key.split("/")[0]
        if q["mode"] == "short":
            short[case] = r
        for arm in m.ARMS:
            a = r[arm]
            check(
                set(a) == {"input_sha", "text", "finish", "tokens"}
                and re.fullmatch("[0-9a-f]{64}", a["input_sha"])
                and a["input_sha"] == r["muse"]["input_sha"]
                and type(a["tokens"]) is int
                and 1 <= a["tokens"] <= q["limit"]
                and (a["finish"] == "stop" or a["tokens"] == q["limit"]),
                "Check input or token count for " + key,
            )
            b.grade(q, a)
            if not replication and q["mode"] == "long":
                previous = short[case][arm]
                if a["input_sha"] != previous["input_sha"] or not b.extends(
                    previous, a
                ):
                    mismatches["prefix"].append(key + "/" + arm)
    scores = measure(rows, PAIR, replication=replication)
    predictions = equations.predictions(rows) if replication else b.verdicts(scores)
    return {
        "scores": scores,
        "mismatches": mismatches,
        "predictions": None if any(mismatches.values()) else predictions,
    }


def assemble(folder, *, replication=False):
    """Read each stream in order, never mutate the original files."""
    rows = equations.questions() if replication else b.panel()
    old = pilot()
    fresh = []
    for q in rows:
        q["reused"] = b.reused(q)
        if q["reused"]:
            q.update({a: old[q["id"]][a] for a in m.ARMS})
        else:
            fresh.append(q)
    receipt = {"build": m.RUNTIME, "model": m.ORA, "adapter": m.EDIT, "probes": {}}
    for arm in m.ARMS:
        receipt["probes"][arm] = json.loads((folder / f"{arm}.json").read_bytes())
        raw = ex.lines((folder / f"raw-{arm}.jsonl").read_bytes())
        for q, a in zip(fresh, raw, strict=True):
            check(
                a.pop("id") == q["id"] and a.pop("limit") == q["limit"],
                "Wrong raw order or budget",
            )
            q[arm] = a
    stats = report(rows, receipt, replication=replication)
    name = "equations" if replication else "budget"
    return {
        f"{name}.jsonl": ex.encode(rows),
        f"{name}-checks.json": ex.encode([receipt]),
        f"{name}-scores.json": ex.encode([stats]),
    }


def verify(*, replication=False):
    name = "equations" if replication else "budget"
    rows = ex.lines(read(f"{name}.jsonl"))
    stats = report(
        rows, json.loads(read(f"{name}-checks.json")), replication=replication
    )
    check(
        ex.encode([stats]) == read(f"{name}-scores.json"), "Changed " + name + " scores"
    )
    return rows, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--equations", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    files = assemble(folder, replication=args.equations)
    check(not any((folder / name).exists() for name in files), "Export already exists")
    for name, data in files.items():
        with (folder / name).open("xb") as f:
            f.write(data)
