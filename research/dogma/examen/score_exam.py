# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score complete replies, count changed facts in pairs, and compare the same items."""

from statistics import median

import examen as ex
from examen import check


def margin(expected, logits):
    i = ex.DIGITS.index(expected)
    return logits[i] - max(v for j, v in enumerate(logits) if i != j)


def compare(items, before):
    check(len(items) == len(before) > 0 and len(items) % 2 == 0, "Incomplete pairs")
    check([x["id"] for x in items] == [x["id"] for x in before], "Different records")
    correct = sum(x["right"] for x in items)
    gains = []
    losses = []
    pair_gains = []
    pair_losses = []
    both = stuck = changed = 0
    for new, old in zip(items, before, strict=True):
        if new["right"] != old["right"]:
            (gains if new["right"] else losses).append(new["id"])
        else:
            changed += new["text"] != old["text"]
    for i in range(0, len(items), 2):
        a, b = items[i : i + 2]
        pair = a["id"].removesuffix("-a")
        check(a["id"] == pair + "-a" and b["id"] == pair + "-b", "Different pair")
        stuck += a["value"] is not None and a["value"] == b["value"]
        now = a["right"] and b["right"]
        both += now
        if now != (before[i]["right"] and before[i + 1]["right"]):
            (pair_gains if now else pair_losses).append(pair)
    result = {
        "size": len(items),
        "correct": correct,
        "both": both,
        "stuck": stuck,
        "invalid": sum(x["value"] is None for x in items),
        "gains": gains,
        "losses": losses,
        "changed_same": changed,
        "pair_gains": pair_gains,
        "pair_losses": pair_losses,
    }
    if all("margin" in row for row in items + before):
        result["movement"] = median(
            abs(a["margin"] - b["margin"]) for a, b in zip(items, before, strict=True)
        )
    return result


def summarize(questions, items, baseline=None):
    if baseline is None:
        baseline = items
    check([x["id"] for x in questions] == [x["id"] for x in items], "Changed order")

    def select(data, task):
        return [r for q, r in zip(questions, data, strict=True) if q["task"] == task]

    all_tasks = {k: compare(select(items, k), select(baseline, k)) for k in ex.TASKS}
    return {"all": compare(items, baseline), **all_tasks}


def predictions(reports):
    mlp = reports["mlp"]["all"]
    full = reports["full"]["all"]
    return {
        "preservation": not mlp["losses"],
        "tradeoff": len(mlp["losses"]) < len(full["losses"])
        and full["both"] > mlp["both"],
        "movement": mlp["movement"] < full["movement"],
    }


def study(records, controls):
    check(len(records) == len(controls) == 80, "Expected all four runs and controls")
    by_arm = {arm: [{"id": r["id"], **r[arm]} for r in records] for arm in ex.ARMS}
    reports = {
        arm: summarize(records, rows, by_arm["base"]) for arm, rows in by_arm.items()
    }
    matched = sum(r["exact"] for r in controls)
    return {
        "runs": reports,
        "matched": matched,
        "predictions": predictions(reports) if matched == 80 else None,
    }
