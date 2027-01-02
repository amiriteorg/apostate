# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · check what a model edit keeps, without offsetting losses with gains."""

import forms
from lectio import check, ex, read

import pairs

SEED = 111
REPLICATION = 112
STUDIES = {SEED: "retention", REPLICATION: "replication"}
TASKS = (*pairs.TASKS, "settings")


def panel(seed=SEED):
    rows = pairs.panel(seed)
    for block in (0, 1):
        for q in forms.panel(2 * seed + block):
            if q["task"] == "settings":
                member = q["case"].split("-")[1]
                pair = f"settings-{6 * block + int(member[:-1])}"
                rows.append({**q, "case": pair + member[-1], "pair": pair})
    for q in rows:
        q["id"] = f"retention-{seed}-{q['case']}/{q['form']}"
    return rows


def registered(seed):
    """Validate the frozen questions, including keys and order, before collection."""
    check(seed in STUDIES, "Choose registered sample 111 or 112")
    rows = panel(seed)
    plan = read("RETENTION.md" if seed == SEED else "REPLICATE.md")
    check(ex.sha(ex.encode(rows)).encode() in plan, "Registration changed")
    return rows


def decision(right, solved, lost, broken):
    """Apply to one task in one format. Losses count even on a weak baseline."""
    if lost >= 2 or broken:
        return "regression"
    if right < 8 or solved < 3:
        return "insufficient"
    return "pass"


def overall(decisions):
    for status in ("regression", "insufficient", "pass"):
        if status in decisions:
            return status
    raise ValueError("Missing comparisons")


def predictions(results):
    return {
        "settings": all(
            cell["decision"] == "pass" and not cell["lost"]
            for cell in results["settings"].values()
        ),
        "loops": sum(x["changed"] for x in results["python"].values())
        > sum(x["changed"] for t in ("race", "settings") for x in results[t].values()),
        "race": results["race"]["json"]["pairs_before"] > 0,
    }


def replication_predictions(results):
    losses = {
        f: sum(len(group[f]["lost"]) for group in results.values()) for f in forms.FORMS
    }
    return {
        "json_regression": any(
            group["json"]["decision"] == "regression" for group in results.values()
        ),
        "more_json_losses": losses["json"] > losses["plain"],
        "settings": predictions(results)["settings"],
    }
