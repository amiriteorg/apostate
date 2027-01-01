# SPDX-License-Identifier: AGPL-3.0-or-later
"""Litany retrieval. All ranking calculations are offline and use no learned judge."""

import math

import litany as l
from litany import check

SIZES = {"qwen": 1024, "concordance": 128, "q8": 1024}
ARCHIVES = ("prose", "fields")
EPS = 1e-6


def texts():
    source = {}
    for q in l.panel((*l.CELLS, *ARCHIVES)):
        key, index = q["id"].rsplit("/", 1)
        if index == "0":
            source[key] = "\n".join(q["prompt"].splitlines()[1:-1])
    check(len(source) == len(set(source.values())) == 224, "Unexpected records")
    return source


def reverse(key):
    return key[:-1] + ("1" if key[-1] == "0" else "0")


def cosine(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True)) / (
        math.hypot(*a) * math.hypot(*b)
    )


def outcome(margin):
    if abs(margin) <= EPS:
        return "tie"
    return "win" if margin > 0 else "loss"


def compare(rows):
    source = texts()
    index = {}
    for r in rows:
        k, m = r["id"], r["encoder"]
        v = r["vector"]
        check(
            k in source and (m, k) not in index and r["text"] == source[k],
            "Invalid vector ID or text",
        )
        check(
            len(v) == SIZES[m]
            and all(type(x) in (float, int) and math.isfinite(x) for x in v)
            and abs(math.hypot(*v) - 1) < 1e-4,
            "Invalid vector",
        )
        index[m, k] = v
    check(len(index) == len(source) * len(SIZES), "Incomplete vector table")
    patterns = {q["id"].split("/")[1]: q["pattern"] for q in l.panel(["fields"])}
    result = []
    for m in SIZES:
        for k in source:
            form, case, turn = k.split("/")
            if form not in l.CELLS:
                continue
            for style in ARCHIVES:
                correct = f"{style}/{case}/{turn}"
                other = reverse(correct)
                s, t, u, v = [
                    cosine(index[m, a], index[m, b])
                    for a in (k, reverse(k))
                    for b in (correct, other)
                ]
                margin = s - t
                diff = margin - (u - v)
                result.append(
                    {
                        "encoder": m,
                        "query": k,
                        "archive": style,
                        "pattern": patterns[case],
                        "match": correct,
                        "opposite": other,
                        "same": s,
                        "reversed": t,
                        "counter_same": u,
                        "counter_reversed": v,
                        "margin": margin,
                        "difference": diff,
                        "raw": outcome(margin),
                        "paired": outcome(diff),
                    }
                )
    return result


def summarize(rows):
    groups = {}
    outcomes = {}
    for m in SIZES:
        part = [x for x in rows if x["encoder"] == m]
        outcomes[m] = {(x["query"], x["archive"]): x["raw"] for x in part}
        scores = {}
        for label in ("all", "agree", "split", *ARCHIVES):
            subset = [x for x in part if label in ("all", x["pattern"], x["archive"])]
            result = {"n": len(subset)}
            for method in ("raw", "paired"):
                wins = {
                    (r["query"], r["archive"]) for r in subset if r[method] == "win"
                }
                result[method] = len(wins)
                result[method + "_ties"] = sum(x[method] == "tie" for x in subset)
                result[method + "_both"] = sum(
                    k.endswith("/0") and (reverse(k), a) in wins for k, a in wins
                )
            result["gains"] = sum(
                r["raw"] != "win" and r["paired"] == "win" for r in subset
            )
            result["losses"] = sum(
                r["raw"] == "win" and r["paired"] != "win" for r in subset
            )
            scores[label] = result
        groups[m] = scores
    base = groups["qwen"]
    raw = base["all"]["raw"]
    retained = sum(
        v == "win" and outcomes["concordance"][k] == "win"
        for k, v in outcomes["qwen"].items()
    )
    matched = sum(v == outcomes["q8"][k] for k, v in outcomes["qwen"].items())
    return {
        "encoders": groups,
        "retained": retained,
        "matched": matched,
        "predictions": {
            "split": base["agree"]["raw"] - base["split"]["raw"] >= 12,
            "difference": base["all"]["paired"] - raw >= 12
            and base["agree"]["paired"] >= base["agree"]["raw"],
            "retention": raw > 0 and retained * 100 >= 95 * raw,
            "portability": matched * 100 >= 90 * 384,
        },
    }
