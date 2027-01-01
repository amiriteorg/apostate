# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search a whole archive or rerank a fixed shortlist. No labels enter ranking."""

import argparse
import math
from pathlib import Path

import litany as l
import vectors
from litany import check

import retrieval as r

PROJECTS = ("Abbey", "Cedar", "Ember", "Flint", "Grove", "Iris", "Lantern", "Quill")
RULES = ("ordinary", "global", "shortlist")


def collection():
    data = {}
    for project in PROJECTS:
        for i in range(4):
            sync, history = i // 2, i % 2
            opts = ("disabled", "enabled")
            states = ("off", "on")
            k = f"{project}/{i}"
            data["doc/" + k] = (
                f"Workspace {project}. Chat history: {opts[history]}. Cloud sync: {opts[sync]}."
            )
            data["query/" + k] = (
                f"Find the {project} workspace with cloud sync turned {states[sync]} and chat history turned {states[history]}."
            )
    return data


def opposite(key):
    return key[:-1] + str(3 - int(key[-1]))


def order(items, scores):
    return sorted(items, key=lambda k: (-scores[k], k))


def rank(query, foil, docs, limit=4):
    check(
        2 <= limit <= len(docs), "Choose a shortlist between two and the archive size"
    )
    base = {k: r.cosine(query, x) for k, x in docs.items()}
    difference = {k: base[k] - r.cosine(foil, x) for k, x in docs.items()}
    ordered = order(docs, base)
    return (
        {
            "ordinary": ordered,
            "global": order(docs, difference),
            "shortlist": order(ordered[:limit], difference),
        },
        base,
        difference,
    )


def evaluate(rows):
    texts = collection()
    index = {}
    for row in rows:
        k, m, x = row["id"], row["encoder"], row["vector"]
        check(
            k in texts
            and texts[k] == row["text"]
            and (m, k) not in index
            and len(x) == r.SIZES[m]
            and abs(math.hypot(*x) - 1) < 1e-4,
            "Invalid vector",
        )
        index[m, k] = x
    check(len(index) == 192, "Missing vectors")
    results = []
    for m in r.SIZES:
        docs = {k[4:]: index[m, k] for k in texts if k.startswith("doc/")}
        for key in docs:
            query = "query/" + key
            ranking, base, diff = rank(index[m, query], index[m, opposite(query)], docs)
            row = {
                "encoder": m,
                "target": key,
                "query": texts[query],
                "opposite": texts[opposite(query)],
                "position": ranking["ordinary"].index(key) + 1,
            }
            for rule, ids in ranking.items():
                scores = base if rule == "ordinary" else diff
                margin = scores[ids[0]] - scores[ids[1]]
                row[rule] = ids[0]
                row[rule + "_margin"] = margin
                row[rule + "_right"] = ids[0] == key and margin > r.EPS
            results.append(row)
    return results


def summarize(rows):
    result = {}
    for m in r.SIZES:
        part = [x for x in rows if x["encoder"] == m]
        out = {"retrieved": sum(x["position"] <= 4 for x in part)}
        for rule in RULES:
            out[rule] = {
                "right": sum(x[rule + "_right"] for x in part),
                "wrong_project": sum(
                    x[rule].split("/")[0] != x["target"].split("/")[0] for x in part
                ),
                "ties": sum(x[rule + "_margin"] <= r.EPS for x in part),
                "gains": sum(
                    x[rule + "_right"] and not x["ordinary_right"] for x in part
                ),
                "losses": sum(
                    not x[rule + "_right"] and x["ordinary_right"] for x in part
                ),
            }
        result[m] = out
    a, b, c = (result["qwen"][k] for k in RULES)
    return {
        "encoders": result,
        "predictions": {
            "project": b["wrong_project"] >= a["wrong_project"] + 8,
            "shortlist": c["right"] >= a["right"] + 4
            and c["wrong_project"] <= a["wrong_project"],
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("route", choices=("q8", "local"))
    cli.add_argument("out", type=Path)
    cli.add_argument("--base", type=Path)
    args = cli.parse_args()
    check(not args.out.exists(), "Use a new file")
    data = list(vectors.generate(args.route, args.base, collection(), ("query",)))
    with args.out.open("xb") as f:
        for row in data:
            f.write((l.c.compact(row) + "\n").encode())
    print(len(data), "vectors")
