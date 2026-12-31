# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained HTML comparison of complete Ordeal runs."""

import json

import ordeal as o


def summary(runs):
    base = next(iter(runs.values()))
    return {
        name: {**o.summary(rows), **o.compare(base, rows)}
        for name, rows in runs.items()
    }


def page(runs, screen=None):
    if list(runs) not in (["Before", "After"], ["stock", "random", "edit", "off"]):
        raise ValueError("Check run order")
    data = {
        "tasks": o.cases(),
        "summary": summary(runs),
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
    raw = json.dumps(
        data, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    html = o.read("page.html.in").decode()
    if html.count("@@DATA@@") != 1:
        raise ValueError("Missing HTML slot")
    return html.replace("@@DATA@@", raw).encode()
