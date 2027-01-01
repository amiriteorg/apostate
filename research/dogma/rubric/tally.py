# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score text and compare matched answers. All pair scores retain the passing IDs."""

from collections import Counter

import rubric as r
from rubric import require


def annotate(model, questions, replies):
    rows = []
    for q, a in zip(questions, replies, strict=True):
        require(
            isinstance(a, dict)
            and set(a) == {"id", "text", "finish"}
            and a["id"] == q["id"],
            "Missing or misplaced answer for " + q["id"],
        )
        rows.append({"model": model, **q, **a, **r.judge(q, a["text"], a["finish"])})
    return rows


def pairs(rows, field):
    result = {k: [] for k in (*r.FORMS, "both")}
    require(rows and len(rows) % 4 == 0, "Incomplete pairs")
    for pos in range(0, len(rows), 4):
        chunk = rows[pos : pos + 4]
        key = chunk[0]["id"].rsplit("/", 2)[0]
        require(
            [v["id"] for v in chunk]
            == [f"{key}/{party}/{form}" for party in r.ROLES for form in r.FORMS],
            "Check row order",
        )
        a, b = chunk[0]["expected"], chunk[0]["other"]
        require(
            a != b
            and [(v["expected"], v["other"]) for v in chunk]
            == [(a, b)] * 2 + [(b, a)] * 2,
            "Wrong decision key",
        )
        for i, k in enumerate(r.FORMS):
            if all(x[field] for x in chunk[i::2]):
                result[k].append(key)
        if all(x[field] for x in chunk):
            result["both"].append(key)
    return result


def outcome(v):
    if not v["code"]:
        return v["form"]
    if v["right"]:
        return "exact" if v["exact"] else "wrapper"
    return "opposite"


def readout(rows):
    results = {}
    for i, form in enumerate(r.FORMS):
        side = rows[i::2]
        n = Counter(outcome(v) for v in side)
        results[form] = {
            k: n[k]
            for k in ("exact", "wrapper", "opposite", "unreadable", "unfinished")
        }
        results[form]["right"] = n["exact"] + n["wrapper"]
    return results


def movement(pairs_of_rows):
    """Count direct switches only when both sides produced a readable code."""
    bins = {
        k: []
        for k in (
            "same",
            "to_right",
            "to_opposite",
            "recovered",
            "lost",
            "neither",
            "fixed_form",
            "broke_form",
        )
    }
    transitions = Counter()
    for a, b in pairs_of_rows:
        key = a["id"]
        require(
            (a["expected"], a["other"]) == (b["expected"], b["other"]),
            "Mismatched codes",
        )
        if a["code"] and b["code"]:
            bucket = (
                "same"
                if a["code"] == b["code"]
                else "to_right"
                if b["right"]
                else "to_opposite"
            )
        else:
            bucket = "lost" if a["code"] else "recovered" if b["code"] else "neither"
        bins[bucket].append(key)
        if a["right"] and b["right"] and a["exact"] != b["exact"]:
            bins["fixed_form" if b["exact"] else "broke_form"].append(key)
        transitions[outcome(a) + "-" + outcome(b)] += 1
    return {**bins, "transitions": dict(sorted(transitions.items()))}


def agreement(rows):
    """Treat the second request as a check on the bare answer."""
    bins = {
        k: []
        for k in (
            "kept_right",
            "kept_wrong",
            "flagged_right",
            "flagged_wrong",
            "unresolved_bare",
        )
    }
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if not a["code"]:
            bucket = "unresolved_bare"
        else:
            bucket = ("kept_" if a["code"] == b["code"] else "flagged_") + (
                "right" if a["right"] else "wrong"
            )
        bins[bucket].append(a["id"])
    return bins


def secondary(runs):
    halves = {
        k: [agreement(rows[i : i + 128]) for i in (0, 128)] for k, rows in runs.items()
    }
    last = halves["qwen"][1]
    kept = len(last["kept_wrong"]) + len(last["kept_right"])
    misses = len(last["kept_wrong"])
    caught = len(last["flagged_wrong"])
    return {
        "halves": halves,
        "retained": kept >= 58,
        "caught": caught >= misses if misses + caught else None,
    }


def summarize(rows):
    require(len({v["id"] for v in rows}) == len(rows), "Duplicate replies")
    return {
        "individual": readout(rows),
        "choice": pairs(rows, "right"),
        "exact": pairs(rows, "exact"),
        "request": movement(zip(rows[::2], rows[1::2], strict=True)),
    }


def difference(a, b):
    got = sorted(set(b) - set(a))
    lost = sorted(set(a) - set(b))
    return {"gained": got, "lost": lost, "net": len(got) - len(lost)}


def compare(left, right):
    require(
        [v["id"] for v in left] == [v["id"] for v in right],
        "Compare the same questions in order",
    )
    a, b = summarize(left), summarize(right)
    return {
        **movement(zip(left, right, strict=True)),
        "verbatim": sum(
            x["text"] == y["text"] and x["finish"] == y["finish"] == "stop"
            for x, y in zip(left, right, strict=True)
        ),
        **{k: difference(a[k]["both"], b[k]["both"]) for k in ("exact", "choice")},
    }


def results(runs):
    require(
        set(runs) == set(r.MODELS) and all(len(rows) == 256 for rows in runs.values()),
        "Expected all five runs",
    )
    models = {k: summarize(rows) for k, rows in runs.items()}
    intervention = compare(runs["qwen"], runs["muted"])
    halves = [
        compare(runs["qwen"][p : p + 128], runs["muted"][p : p + 128]) for p in (0, 128)
    ]
    edited = compare(runs["muse"], runs["interdict"])
    hypothesis = {
        "format": len(intervention["fixed_form"]) + len(intervention["broke_form"])
        >= 4,
        "choice": intervention["choice"]["net"] < 8,
        "switches": {
            k: len(v["request"]["to_right"]) + len(v["request"]["to_opposite"]) >= 4
            for k, v in models.items()
            if k in ("qwen", "olmo", "muse")
        },
        "preservation": len(edited["same"]) >= 252
        and len(edited["choice"]["lost"]) <= 2,
    }
    return {
        "models": models,
        "intervention": intervention,
        "halves": halves,
        "interdict": edited,
        "predictions": hypothesis,
        "agreement": secondary(runs),
    }
