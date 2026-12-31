# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ordeal Replay. Grade the same questions in two reversed blocks."""

import json
from collections import Counter

import ordeal as o

ORDER = ("stock-1", "edit-1", "random-1", "random-2", "edit-2", "stock-2")
ANCHORS = ("multiples", "closures")
GROUPS = ("math", "format")


def cases():
    rows = [
        json.loads(line, object_pairs_hook=o.unique)
        for line in o.read("replay.jsonl").splitlines()
    ]
    pairs = [f"{family}-{n}" for family in ("count", "trace") for n in range(1, 7)]
    if (
        len(rows) != 26
        or len({q["id"] for q in rows}) != 26
        or len({q["prompt"] for q in rows}) != 26
        or tuple(q["id"] for q in rows[24:]) != ANCHORS
        or [q["pair"] for q in rows[:24]] != [p for p in pairs for _ in range(2)]
        or [q["group"] for q in rows[:24]] != ["math"] * 12 + ["format"] * 12
        or any(
            a["expected"] == b["expected"]
            for a, b in zip(rows[:24:2], rows[1:24:2], strict=True)
        )
    ):
        raise ValueError("Check Replay pairs and repeats")
    return rows


def score(replies):
    if not isinstance(replies, list):
        raise TypeError("Expected a list")
    result = []
    for q, r in zip(cases(), replies, strict=True):
        o.validate(r)
        if r["id"] != q["id"]:
            raise ValueError("Changed order or missing answer")
        status, detail = o.grade(q, r)
        result.append({**q, **r, "status": status, "detail": detail})
    return result


def summary(rows):
    tasks = rows[:24]
    yes = o.passed(tasks)
    return {
        "correct": len(yes),
        "groups": {
            g: sum(q["group"] == g and q["id"] in yes for q in tasks) for g in GROUPS
        },
        "pairs": {
            a["pair"]: a["id"] in yes and b["id"] in yes
            for a, b in zip(tasks[::2], tasks[1::2], strict=True)
        },
        "outcomes": dict(Counter(q["status"] for q in tasks)),
        "anchors": {q["id"]: q["status"] for q in rows[24:]},
    }


def compare(a, b):
    return o.compare(a[:24], b[:24])


def analyze(runs):
    if set(runs) != set(ORDER):
        raise ValueError("Expected all six runs")
    tasks = cases()
    for rows in runs.values():
        if [(r["id"], r["prompt"]) for r in rows] != [
            (q["id"], q["prompt"]) for q in tasks
        ]:
            raise ValueError("Question mismatch")
    scores = {name: summary(runs[name]) for name in ORDER}
    both = {}
    either = {}
    changes = {}
    for mode in ("stock", "random", "edit"):
        a, b = (runs[f"{mode}-{n}"] for n in (1, 2))
        left, right = o.passed(a[:24]), o.passed(b[:24])
        both[mode] = left & right
        either[mode] = left | right
        changes[mode] = {
            "pass_flips": sorted(left ^ right),
            "answers_changed": compare(a, b)["changed"],
            "passed_twice": sorted(both[mode]),
            "pairs_twice": [
                q["pair"]
                for q, r in zip(tasks[:24:2], tasks[1:24:2], strict=True)
                if {q["id"], r["id"]} <= both[mode]
            ],
        }
    diffs = {
        name: compare(runs["stock-" + name[-1]], runs[name])
        for name in ORDER
        if not name.startswith("stock")
    }
    gained = both["edit"] - either["stock"]
    unique = gained - either["random"]
    losses = set(diffs["edit-1"]["lost"] + diffs["edit-2"]["lost"])
    distinct = {q["pair"] for q in tasks[:24] if q["id"] in unique}
    return {
        "scores": scores,
        "vs_stock": diffs,
        "repeat": changes,
        "gained_twice": sorted(gained),
        "edit_only": sorted(unique),
        "edit_only_pairs": sorted(distinct),
        "lost_twice": sorted(both["stock"] - either["edit"]),
        "lost_either": sorted(losses),
        "advance": len(distinct) >= 2 and not losses,
    }
