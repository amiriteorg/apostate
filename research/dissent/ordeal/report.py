# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained HTML comparison of complete Ordeal runs."""

import json

import ordeal as o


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
    raw = json.dumps(
        data, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    html = o.read("page.html.in").decode()
    if html.count("@@DATA@@") != 1:
        raise ValueError("Missing HTML slot")
    return html.replace("@@DATA@@", raw).encode()
