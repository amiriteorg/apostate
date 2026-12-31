# SPDX-License-Identifier: AGPL-3.0-or-later
"""Secondary analysis. Does the wrong reply solve the paired question?"""

import ordeal as o
import replay


def matches(rows):
    tasks = replay.cases()
    if [q["id"] for q in rows] != [q["id"] for q in tasks]:
        raise ValueError("Check paired question order")
    hits = []
    for i, task in enumerate(tasks[:24]):
        j = i ^ 1
        if task["pair"] != tasks[j]["pair"]:
            raise ValueError("Broken pair")
        if (
            o.grade(task, rows[i])[0] == "wrong"
            and o.grade(tasks[j], rows[j])[0] == "pass"
            and o.grade(tasks[j], rows[i])[0] == "pass"
        ):
            hits.append(task["id"])
    return hits


def analyze(runs):
    if set(runs) != set(replay.ORDER):
        raise ValueError("Expected both blocks")
    hits = {name: matches(runs[name]) for name in replay.ORDER}
    targets = [f"trace-{n}-list" for n in range(1, 7)]
    return {
        "matches": hits,
        "targets": targets,
        "stock_repeat_count": len(set(targets) & set(hits["stock-2"])),
        "all_six_repeated": set(targets) <= set(hits["stock-2"]),
    }
