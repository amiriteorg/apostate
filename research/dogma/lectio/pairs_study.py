# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score changed questions and compare two models on identical denominators."""

import argparse
import json
import re
from pathlib import Path

import forms
import forms_study
from lectio import check, ex, read
from muse_lectio import RUNTIME

import pairs


def groups(rows):
    by_pair = {}
    for q in rows:
        by_pair.setdefault(q["pair"], {}).setdefault(q["case"], {})[q["form"]] = q
    return by_pair


def scores(group, arm, form):
    right = valid = solved = valid_pairs = same = recoverable = 0
    for members in group.values():
        a, b = [m[form] for m in members.values()]
        x, y = forms.grade(a, a[arm]), forms.grade(b, b[arm])
        for q, (mark, value) in ((a, x), (b, y)):
            right += mark == "right"
            valid += mark in ("right", "wrong")
            recoverable += mark == "other" and value == q["expected"]
        solved += x[0] == y[0] == "right"
        if forms.comparable(x, y):
            valid_pairs += 1
            same += x[1] == y[1]
    return {
        "right": right,
        "valid": valid,
        "recoverable": recoverable,
        "solved": solved,
        "valid_pairs": valid_pairs,
        "same": same,
    }


def effects(rows, arms):
    # A swap is one fix and one loss in the *same* pair.
    changes = {
        a: {"fixed": [], "lost": [], "both_wrong": [], "excluded": []} for a in arms
    }
    for key, q, x, y in forms.comparisons(rows, arms):
        if key == "edit":
            continue
        change = forms_study.change(x, y)
        if change != "same":
            changes[key][change].append(q["case"])
    for v in changes.values():
        v["swapped"] = sorted(
            {c[:-1] for c in v["fixed"]} & {c[:-1] for c in v["lost"]}
        )
    return changes


def consistent(group, arm):
    """Descriptive check. A scenario must pass on both questions in both formats."""
    return [
        pair
        for pair, members in group.items()
        if all(
            forms.grade(q, q[arm])[0] == "right"
            for m in members.values()
            for q in m.values()
        )
    ]


def cross(group, left, right):
    """Compare file and format on the same questions, including wrong-to-wrong moves."""
    totals = {"eligible": 0, "format": 0, "model": 0}
    directions = {
        k: {"fixed": 0, "lost": 0, "both_wrong": 0} for k in ("format", "model")
    }
    changes = {k: [] for k in ("format", "model", "both", "neither", "excluded")}
    for members in group.values():
        for case, versions in members.items():
            a, b, c, d = [
                forms.grade(versions[f], versions[f][arm])
                for arm in (left, right)
                for f in ("plain", "json")
            ]
            if not (forms.comparable(a, b) and forms.comparable(c, d)):
                changes["excluded"].append(case)
                continue
            totals["eligible"] += 1
            moved = set()
            for key, x, y in (
                ("format", a, b),
                ("format", c, d),
                ("model", a, c),
                ("model", b, d),
            ):
                change = forms_study.change(x, y)
                if change != "same":
                    moved.add(key)
                    totals[key] += 1
                    directions[key][change] += 1
            label = "both" if len(moved) == 2 else next(iter(moved), "neither")
            changes[label].append(case)
    return {**totals, "cases": changes, "directions": directions}


def measure(rows, arms):
    result = {}
    for task in ("all", *pairs.TASKS):
        subset = [q for q in rows if task == "all" or q["task"] == task]
        group = groups(subset)
        out = result[task] = {
            "pairs": len(group),
            "scores": {
                arm: {f: scores(group, arm, f) for f in forms.FORMS} for arm in arms
            },
            "changes": effects(subset, arms),
            "consistent": {arm: consistent(group, arm) for arm in arms},
        }
        if len(arms) >= 2:
            out["cross"] = cross(group, *arms[:2])
    return result


def check_reply(q, a):
    check(
        set(a)
        == {
            "input_sha",
            "tokens_sha",
            "input",
            "tokens",
            "text",
            "finish",
        }
        and all(re.fullmatch("[a-f0-9]{64}", a[k]) for k in ("input_sha", "tokens_sha"))
        and type(a["input"]) is int
        and 0 < a["input"] <= 512 - q["limit"]
        and type(a["tokens"]) is int
        and 0 < a["tokens"] <= q["limit"]
        and (a["finish"] == "stop" or a["tokens"] == q["limit"]),
        "Wrong input or length for " + q["id"],
    )
    ex.digit(a)


def validated(q, a, arm):
    check(
        a["id"] == q["id"]
        and a["prompt_sha"] == q["prompt_sha"]
        and a["weight"] == pairs.WEIGHTS[arm],
        "Wrong model or request order for " + q["id"],
    )
    reply = {k: v for k, v in a.items() if k not in ("id", "prompt_sha", "weight")}
    check_reply(q, reply)
    return reply


def report(rows, receipt):
    items = pairs.panel()
    check(ex.sha(ex.encode(items)).encode() in read("PAIRS.md"), "Registration changed")
    check(
        receipt["build"] == RUNTIME
        and receipt["weights"] == pairs.WEIGHTS
        and set(receipt["reverse"]) == set(pairs.ARMS),
        "Wrong model or runtime",
    )
    inputs, mismatches = [], []
    for q, row in zip(items, rows, strict=True):
        check(
            set(row) == set(q) | set(pairs.ARMS) and all(q[k] == row[k] for k in q),
            "Changed question",
        )
        for arm in pairs.ARMS:
            check_reply(q, row[arm])
        if any(
            row["ora"][k] != row["gsq"][k] for k in ("input_sha", "tokens_sha", "input")
        ):
            inputs.append(q["id"])
    for arm in pairs.ARMS:
        for q, a in zip(pairs.controls(rows), receipt["reverse"][arm], strict=True):
            if validated(q, a, arm) != q[arm]:
                mismatches.append([arm, q["id"]])
    stats = measure(rows, pairs.ARMS)
    return {
        "scores": stats,
        "input_mismatches": inputs,
        "replay_mismatches": mismatches,
        "predictions": None if inputs or mismatches else pairs.predictions(stats),
    }


def verify():
    rows = ex.lines(read("pairs.jsonl"))
    stats = report(rows, json.loads(read("pairs-checks.json")))
    check(ex.encode([stats]) == read("pairs-scores.json"), "Changed pair scores")
    return rows, stats


def assemble(folder):
    rows = pairs.panel()
    reverse = {}
    for arm in pairs.ARMS:
        stream = ex.lines((folder / arm / "primary.jsonl").read_bytes())
        for q, a in zip(rows, stream, strict=True):
            q[arm] = validated(q, a, arm)
        reverse[arm] = ex.lines((folder / arm / "reverse.jsonl").read_bytes())
    checks = {"build": RUNTIME, "weights": pairs.WEIGHTS, "reverse": reverse}
    stats = report(rows, checks)
    files = {
        "pairs.jsonl": rows,
        "pairs-checks.json": [checks],
        "pairs-scores.json": [stats],
    }
    check(not any((folder / k).exists() for k in files), "Export already exists")
    for name, entries in files.items():
        with (folder / name).open("xb") as file:
            file.write(ex.encode(entries))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    assemble(p.parse_args().folder)
