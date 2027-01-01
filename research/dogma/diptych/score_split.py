# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare four runs on the same records. Count switches in both directions."""

from collections import Counter

import diptych as d
from diptych import ARMS, PARTS, check

CATEGORIES = ("attention", "mlp", "both", "joint")
EFFECTS = ("gain", "loss", "kept", "miss")


def effect(base, variant):
    if base:
        return "kept" if variant else "loss"
    return "gain" if variant else "miss"


def source(row):
    """Classify agreement with a changed full answer, independent of correctness."""
    if any(row[k] is None for k in ARMS) or row["base"] == row["full"]:
        return None
    a, m = (row[x] == row["full"] for x in PARTS)
    if a and m:
        return "both"
    if a or m:
        return "attention" if a else "mlp"
    return "joint"


def valid(value):
    return (
        type(value) is str
        and bool(value)
        and value == value.strip()
        and value.isprintable()
    )


def compare(rows):
    """Exact categorical comparison. A null is unscorable and cannot match a target."""
    check(rows, "Empty panel")
    seen = set()
    by_arm = {a: Counter() for a in ARMS}
    by_effect = {e: Counter() for e in EFFECTS}
    changes = []
    for row in rows:
        check(
            type(row) is dict and set(row) == {"id", "expected", *ARMS},
            "Expected id, expected, base, attention, mlp and full",
        )
        check(valid(row["id"]) and row["id"] not in seen, "Duplicate or invalid ID")
        seen.add(row["id"])
        check(
            valid(row["expected"])
            and all(row[k] is None or valid(row[k]) for k in ARMS),
            "Use nonempty labels or null for missing outputs",
        )
        right = {a: row[a] == row["expected"] for a in ARMS}
        for a in ARMS:
            c = by_arm[a]
            c["correct"] += right[a]
            c["invalid"] += row[a] is None
            c[effect(right["base"], right[a])] += 1
        e = effect(right["base"], right["full"])
        match = source(row)
        if e in ("gain", "loss"):
            by_effect[e][match or "invalid"] += 1
        if row["base"] != row["full"]:
            changes.append({"id": row["id"], "effect": e, "match": match})
    return {
        "size": len(rows),
        "arms": {
            a: {k: c[k] for k in ("correct", "invalid", *EFFECTS)}
            for a, c in by_arm.items()
        },
        "attribution": {
            e: {k: by_effect[e][k] for k in (*CATEGORIES, "invalid")}
            for e in ("gain", "loss")
        },
        "changes": changes,
    }


def labels(row):
    return {
        "id": row["id"],
        "expected": row["expected"],
        **{a: row[a]["letter"] if row[a]["status"] == "choice" else None for a in ARMS},
    }


def detail(q):
    row = labels(q)
    result = {
        "effect": effect(q["base"]["right"], q["full"]["right"]),
        "match": source(row),
    }
    # Keep both operands fixed even if the strongest competing letter changes.
    if result["effect"] in ("gain", "loss") and row["base"] and row["full"]:
        lo, hi = (d.imp.c.CODES.index(row[a]) for a in ("base", "full"))
        delta = {a: q[a]["logits"][hi] - q[a]["logits"][lo] for a in ARMS}
        result.update(
            margins=delta,
            interaction=delta["full"]
            - delta["attention"]
            - delta["mlp"]
            + delta["base"],
        )
    return result


def measures(rows, old):
    result = compare([labels(p) for p in rows])
    del result["changes"]
    for a, v in result["arms"].items():
        v["invented"] = sum(
            p["correct"] == 2 and p[a]["meaning"] in (0, 1) for p in rows
        )
        v["kept_gains"] = sum(p["effect"] == "gain" and p[a]["right"] for p in rows)
        v["recovered"] = sum(p["effect"] == "loss" and p[a]["right"] for p in rows)
        v["new_losses"] = sum(p["effect"] == "kept" and not p[a]["right"] for p in rows)
        v["other_switch"] = sum(
            p["effect"] == "miss" and p[a]["letter"] != p["base"]["letter"]
            for p in rows
        )
        if old:
            counts = Counter(p["item"] for p in rows if p[a]["right"])
            v["reliable"] = sorted(k for k, n in counts.items() if n == 9)
            v["dropped"] = sorted(
                set(result["arms"]["base"]["reliable"]) - set(v["reliable"])
            )
    return result


def predict(old, fresh):
    hist = old["attribution"]
    a, m = PARTS
    loss = hist["loss"]
    gain = hist["gain"]
    gates = {}
    for k in PARTS:
        prior = old["arms"][k]
        new = fresh["arms"][k]
        gates[k] = {
            "gains": prior["kept_gains"] >= 12,
            "recoveries": prior["recovered"] >= 3,
            "losses": prior["loss"] <= 2,
            "stable": not prior["dropped"],
            "unsigned": prior["invented"] + new["invented"] == 0,
            "fresh": new["loss"] == 0,
        }
    return gates, {
        "losses": loss[a] + loss["both"] >= 3 and loss[a] - loss[m] >= 2,
        "gains": gain[m] + gain["both"] >= 10 and gain[m] - gain[a] >= 3,
        "interaction": gain["joint"] + loss["joint"] >= 5,
        "preservation": any(all(g.values()) for g in gates.values()),
    }


def score(panel, controls):
    old, fresh = panel[:162], panel[162:]
    check(len(fresh) == 18 and len(controls) == 54, "Incomplete panel or controls")
    prior = measures(old, True)
    check(
        Counter(p["effect"] for p in old)
        == {"kept": 122, "gain": 16, "loss": 5, "miss": 19}
        and len(prior["arms"]["base"]["reliable"]) == 13,
        "Different original comparison",
    )
    transfer = measures(fresh, False)
    gates, predictions = predict(prior, transfer)
    matched = sum(r["exact"] for r in controls)
    changes = [p for p in old if p["effect"] in ("gain", "loss")]
    diagnostics = Counter(
        "positive"
        if p["interaction"] > 0
        else "negative"
        if p["interaction"] < 0
        else "zero"
        for p in changes
    )
    return {
        "original": prior,
        "fresh": transfer,
        "gates": gates,
        "predictions": predictions,
        "matched": matched,
        "interaction": {k: diagnostics[k] for k in ("positive", "negative", "zero")},
        "advance": [k for k in PARTS if matched == 54 and all(gates[k].values())],
    }
