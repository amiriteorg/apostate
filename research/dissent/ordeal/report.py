# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained HTML comparison of complete Ordeal runs."""

import json
from math import lcm

import ordeal as o
import pair_check
import replay
import replay_keys


def summary(runs, suite=o):
    base = next(iter(runs.values()))
    return {
        name: {**suite.summary(rows), **o.compare(base, rows)}
        for name, rows in runs.items()
    }


def repeat(before, after, again):
    """Report changes on tasks where both unedited runs agree."""
    first, edit, last = map(o.passed, (before, after, again))
    missed = {r["id"] for r in before} - (first | last)
    return {
        "passed_both": sorted(first & last),
        "both_stock_missed": sorted(missed),
        "lost_from_both": sorted((first & last) - edit),
        "recovered": sorted(edit & missed),
        "stock_disagreement": sorted(first ^ last),
    }


def page(runs, screen=None, suite=o, usage=None):
    if list(runs) not in (
        ["Before", "After"],
        ["Before", "After", "Repeat"],
        ["stock", "random", "edit", "off"],
    ):
        raise ValueError("Check run order")
    tasks = suite.cases()
    notes = json.loads(o.read("explanations.json"), object_pairs_hook=o.unique)
    data = {
        "tasks": tasks,
        "explanations": {q["id"]: notes[q["id"]] for q in tasks},
        "usage": usage,
        "summary": summary(runs, suite),
        "screen": screen,
        "answers": {
            name: [
                {k: q[k] for k in ("id", "status", "text", "finish", "detail")}
                for q in rows
            ]
            for name, rows in runs.items()
        },
    }
    for rows in runs.values():
        if [q["id"] for q in rows] != [case["id"] for case in data["tasks"]]:
            raise ValueError("Answer order changed")
    if len(runs) > 2:
        first, new, last = (
            ("stock", "edit", "off")
            if "stock" in runs
            else ("Before", "After", "Repeat")
        )
        data["repeat"] = repeat(runs[first], runs[new], runs[last])
    return render("page.html.in", data)


def render(template, data):
    raw = json.dumps(
        data, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    html = o.read(template).decode()
    if html.count("@@DATA@@") != 1:
        raise ValueError("Missing HTML slot")
    return html.replace("@@DATA@@", raw).encode()


def replay_notes():
    known = json.loads(o.read("explanations.json"))
    notes = {k: known[k] for k in replay.ANCHORS}
    for idx, (lo, hi, a, b, c) in enumerate(replay_keys.COUNTS, 1):
        pool = [n for n in range(lo, hi + 1) if n % c]
        first, second, shared = (
            sum(n % d == 0 for n in pool) for d in (a, b, lcm(a, b))
        )
        intro = (
            f"After removing multiples of {c}, {first} numbers are divisible by {a}, "
            f"{second} by {b} and {shared} by both. "
        )
        notes[f"count-{idx}-one"] = (
            intro
            + f"Remove the overlap twice to exclude it. {first} + {second} − 2 × {shared} = {first + second - 2 * shared}."
        )
        notes[f"count-{idx}-any"] = (
            intro
            + f"Count the overlap once. {first} + {second} − {shared} = {first + second - shared}."
        )
    for idx, (values, k, d, reset) in enumerate(replay_keys.TRACES, 1):
        end = f" The default arguments in g save individual values. Its functions return {[k * x + d for x in values]}."
        notes[f"trace-{idx}-list"] = (
            f"The comprehension has its own i. It ends at {values[-1]}, so every function in f returns {k * values[-1] + d}. The assignment outside changes a different i."
            + end
        )
        notes[f"trace-{idx}-loop"] = (
            f"The loop shares i with the later assignment. At call time i is {reset}, so every function in f returns {k * reset + d}."
            + end
        )
    return notes


def replay_page(runs, usage=None):
    data = {
        "tasks": replay.cases(),
        "stats": replay.analyze(runs),
        "paired": pair_check.analyze(runs),
        "answers": {
            name: [
                {k: q[k] for k in ("text", "status", "finish", "detail")}
                for q in runs[name]
            ]
            for name in replay.ORDER
        },
        "usage": usage,
        "explanations": replay_notes(),
    }
    return render("replay.html.in", data)
