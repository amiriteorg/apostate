# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare code tokens at two positions, independent of the form a model printed."""

import math

import tally
from rubric import require


def position(v, q, words):
    a, b, z = v["wanted"], v["other"], v["logsumexp"]
    require(
        all(math.isfinite(x) for x in (a, b, z)) and max(a, b) <= z + 1e-5,
        "Invalid log normalizer",
    )
    mass = math.exp(a - z) + math.exp(b - z)
    require(0 <= mass <= 1.00001, "Impossible code mass")
    top = v["top"]
    require(type(top) is int and 0 <= top < 151936, "Invalid top token")
    pick = q["expected"] if a > b else q["other"] if b > a else ""
    if top in (words[q["expected"]], words[q["other"]]) and pick:
        require(top == words[pick], "Winner disagrees with logits")
    return {"pick": pick, "margin": a - b, "mass": mass, "top": top}


def annotate(model, qs, raw, replies, words):
    rows = []
    for q, s, a in zip(qs, raw, replies, strict=True):
        require(q["id"] == s["id"] == a["id"], "Ranking order changed")
        row = {"model": model, **q}
        for key in ("start", "inside"):
            v = position(s[key], q, words)
            row.update({key + "_" + k: x for k, x in v.items()})
        requested = "start" if q["id"].endswith("/bare") else "inside"
        pick = row[requested + "_pick"]
        row.update(pick=pick, right=pick == q["expected"])
        row["first_match"] = a["ids"][0] == row["start_top"]
        row["bracket_match"] = (
            a["ids"][1] == row["inside_top"] if a["ids"][0] == words["["] else None
        )
        rows.append(row)
    return rows


def flipped(a, b):
    return bool(a and b and a != b)


def summarize(rows):
    between = {}
    for pos in ("start", "inside"):
        key = pos + "_pick"
        between[pos] = [
            a["id"]
            for a, b in zip(rows[::2], rows[1::2], strict=True)
            if flipped(a[key], b[key])
        ]
    return {
        "pairs": tally.pairs(rows, "right"),
        "right": sum(a["right"] for a in rows),
        "ties": sum(not a["pick"] for a in rows),
        "request": between,
        "prefix": [v["id"] for v in rows if flipped(v["start_pick"], v["inside_pick"])],
        "agreement": {
            k: {
                "checked": sum(v[k] is not None for v in rows),
                "mismatches": [v["id"] for v in rows if v[k] is False],
            }
            for k in ("first_match", "bracket_match")
        },
    }


def results(rankings, comparison):
    models = {k: summarize(rows) for k, rows in rankings.items()}
    gains = tally.difference(
        models["qwen"]["pairs"]["both"], models["muted"]["pairs"]["both"]
    )
    passes = (
        all(v["net"] >= 8 for v in (comparison["choice"], comparison["exact"], gains))
        and len(comparison["to_opposite"]) <= 2
    )
    return {"models": models, "change": gains, "passes": passes}


def same_prefix(free, measured):
    """Exploratory check on free switches only. Fix [ on both requests."""
    require(
        [q["id"] for q in free] == [q["id"] for q in measured] and len(free) % 2 == 0,
        "Unmatched token measurements",
    )
    cases = {key: [] for key in ("persists", "same", "tie", "reversed")}
    for i in range(0, len(free), 2):
        a, b = free[i : i + 2]
        if not flipped(a["code"], b["code"]):
            continue
        x, y = (v["inside_pick"] for v in measured[i : i + 2])
        if not x or not y:
            label = "tie"
        elif x == y:
            label = "same"
        elif (x, y) == (a["code"], b["code"]):
            label = "persists"
        else:
            label = "reversed"
        cases[label].append(a["id"])
    return cases
