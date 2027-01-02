# SPDX-License-Identifier: AGPL-3.0-or-later
"""Join three Muse passes. Count format failures separately from changed integers."""

import argparse
import json
from pathlib import Path

import check_muse
import forms
from lectio import check, ex, read
from muse_lectio import ARMS

PAIR = ARMS[:2]
MARKS = ("right", "wrong", "other", "unknown", "cut")


def change(a, b):
    if not forms.comparable(a, b):
        return "excluded"
    if a[1] == b[1]:
        return "same"
    if b[0] == "right":
        return "fixed"
    return "lost" if a[0] == "right" else "both_wrong"


def measure(rows, arms):
    counts = {}
    for task in forms.TASKS:
        counts[task] = {}
        for form in forms.FORMS:
            block = [q for q in rows if q["task"] == task and q["form"] == form]
            check(len(block) == 12, "Incomplete condition")
            cell = counts[task][form] = {}
            for arm in arms:
                grades = [forms.grade(q, q[arm]) for q in block]
                cell[arm] = {k: sum(mark == k for mark, _ in grades) for k in MARKS}
                cell[arm]["recoverable"] = sum(
                    mark == "other" and value == q["expected"]
                    for (mark, value), q in zip(grades, block, strict=True)
                )

    changes = {}
    for key, q, a, b in forms.comparisons(rows, arms):
        if key not in changes:
            changes[key] = {
                "same": 0,
                "fixed": [],
                "lost": [],
                "both_wrong": [],
                "excluded": [],
            }
        effect = change(a, b)
        if effect == "same":
            changes[key]["same"] += 1
        else:
            label = q["case"] + ("/" + q["form"] if key == "edit" else "")
            changes[key][effect].append(label)
    return {"counts": counts, "changes": changes}


def report(rows, receipt):
    check_muse.check_receipt(receipt)
    questions = forms.panel()
    check(
        ex.sha(ex.encode(questions)).encode() in read("FORMS.md"),
        "Registration mismatch",
    )
    mismatches = []
    for q, row in zip(questions, rows, strict=True):
        check_muse.check_row(q, row)
        if row["muse"] != row["off"]:
            mismatches.append(q["id"])
    return {
        **measure(rows, PAIR),
        "replay_mismatches": mismatches,
        "predictions": None if mismatches else forms.predictions(rows),
    }


def verify():
    rows = ex.lines(read("forms.jsonl"))
    stats = report(rows, json.loads(read("forms-checks.json")))
    check(ex.encode([stats]) == read("forms-scores.json"), "Changed forms scores")
    return rows, stats


def assemble(folder):
    rows = forms.panel()
    receipt = check_muse.load_streams(folder, rows)
    stats = report(rows, receipt)
    files = {
        "forms.jsonl": ex.encode(rows),
        "forms-checks.json": ex.encode([receipt]),
        "forms-scores.json": ex.encode([stats]),
    }
    check(not any((folder / k).exists() for k in files), "Export already exists")
    for name, data in files.items():
        with (folder / name).open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    assemble(parser.parse_args().folder)
