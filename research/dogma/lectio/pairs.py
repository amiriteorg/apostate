# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · vary the question, output format and local model independently."""

import re

import forms
from lectio import check

SEED = 109
TASKS = ("race", "python")
ARMS = ("ora", "gsq", "gemma")
WEIGHTS = {
    "ora": "491b53f91011af31548a3857d96a7a54147b9c4d5191e0c2a1237671b41457ed",
    "gsq": "646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5",
    "gemma": "179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b",
}


def panel(seed=SEED):
    # Use two independent blocks of the existing six-pair tasks.
    blocks = [forms.panel(2 * seed + i) for i in range(2)]
    rows = []
    for task in TASKS:
        for i, block in enumerate(blocks):
            for q in block:
                if q["task"] == task:
                    member = q["case"].split("-")[1]
                    number = i * 6 + int(member[:-1])
                    case = f"{task}-{number}{member[-1]}"
                    rows.append(
                        {
                            **q,
                            "case": case,
                            "id": f"pairs-{seed}-{case}/{q['form']}",
                            "pair": case[:-1],
                        }
                    )
    return rows


def finish_order(prompt):
    """Reconstruct the five bibs from the shuffled head-to-head results."""
    after = dict(re.findall(r"(\d+) beat (\d+)\.", prompt))
    (first,) = after.keys() - set(after.values())
    order = [first]
    for _ in range(4):
        order.append(after[order[-1]])
    check(len(set(order)) == 5, "Check finish order")
    return order


def controls(rows):
    """Repeat the first and last scenario of each task in reverse order."""
    return [q for q in reversed(rows) if q["pair"].split("-")[1] in ("1", "12")]


def predictions(stats):
    a, b, g = ARMS
    r = stats["race"]["scores"]
    p = stats["python"]["scores"]
    data = stats["all"]["cross"]
    return {
        "format": data["format"] > data["model"] if data["eligible"] >= 40 else None,
        "races": all(
            r[k]["json"]["right"] - r[k]["plain"]["right"] >= 3 for k in (a, b)
        ),
        "repeat": (
            max(r[k]["json"]["same"] for k in (a, b)) >= 6
            if min(r[k]["json"]["valid_pairs"] for k in (a, b)) >= 10
            else None
        ),
        "loops": all(
            p[g][f]["solved"] > max(p[k][f]["solved"] for k in (a, b))
            for f in forms.FORMS
        ),
    }
