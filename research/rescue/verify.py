# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the evidence IDs, changes, paired interval and decision offline."""

import argparse
import hashlib
import json
import random
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {
    "results": "233b4db766762c3e3c83de11b136a211d96a362c9b82d6574c2dc36bbc432938",
    "replay": "55217372ce021a78229b0be2e854f76c2887dbb5d809431ec53f8c289f58fbac",
}
METHODS = {"swap": ("short", 5), "lexical": ("words", 5), "six": ("short", 6)}


def require(ok, what):
    if not ok:
        raise ValueError(f"Check {what}.")


def eligible(labels, complete=False):
    return [
        i
        for i, (_, _, gold, _) in enumerate(labels["rows"])
        if gold and (complete or labels["excluded"][i] is None)
    ]


def hit(gold, rows):
    return any(i in gold for i in rows)


def counts(data, complete=False):
    labels = data["labels"]
    ids = eligible(labels, complete)
    bounds = labels["bounds"]

    def found(i, key, n=5):
        return hit(labels["rows"][i][2], data["runs"][i][key][:n])

    dropped = [i for i in ids if data["runs"][i]["gate"][0] > 5]
    missed = [i for i in dropped if found(i, "all")]
    selected = 0
    for i in ids:
        rank, *papers = data["runs"][i]["gate"]
        selected += (
            sum(bounds[p + 1] - bounds[p] for p in papers) if rank else bounds[-1]
        )
    result = {
        "n": len(ids),
        "all": sum(found(i, "all") for i in ids),
        "dropped": len(dropped),
        "missed": missed,
        "outside": sum(data["runs"][i]["outside"] is not None for i in ids),
        "vectors": selected,
        "full_vectors": len(ids) * bounds[-1],
    }
    for method, (key, n) in METHODS.items():
        before = {i for i in ids if found(i, key, n)}
        after = {i for i in ids if found(i, method, n)}
        result[method] = {
            "before": len(before),
            "after": len(after),
            "gained": sorted(after - before),
            "lost": sorted(before - after),
            "recovered": sorted(after.intersection(missed)),
        }
    return result


def interval(labels, stats):
    gains, losses = set(stats["gained"]), set(stats["lost"])
    groups = defaultdict(list)
    for i in eligible(labels):
        groups[labels["rows"][i][1]].append(int(i in gains) - int(i in losses))
    pairs = [(sum(groups[j]), len(groups[j])) for j in sorted(groups)]
    rng = random.Random(68)
    n = len(pairs)
    draws = []
    for _ in range(10000):
        delta = size = 0
        for _ in range(n):
            change, count = pairs[rng.randrange(n)]
            delta += change
            size += count
        draws.append(delta / size)
    draws.sort()
    return [draws[249], draws[9749]]


def summary(data, name):
    out = {"fresh": counts(data), "complete": counts(data, True)}
    if name == "results":
        out["interval"] = interval(data["labels"], out["fresh"]["swap"])
        # The audit enforces the unchanged prefix and the external BM25 rule.
        out["passed"] = out["interval"][0] > 0
    return out


def audit_row(row, bounds, owner):
    rank, *docs = row["gate"]
    require(
        type(rank) is int
        and 0 <= rank < len(bounds)
        and len(docs) == len(set(docs)) == (5 if rank else 0)
        and all(type(x) is int and 0 <= x < len(bounds) - 1 for x in docs),
        "paper selection",
    )
    require(
        (docs.index(owner) + 1 if owner in docs else None)
        == (rank if 1 <= rank <= 5 else None),
        "source rank",
    )

    def valid(i):
        return type(i) is int and 0 <= i < bounds[-1]

    def selected(i):
        return not rank or bisect_right(bounds, i) - 1 in docs

    for key, n in (("short", 6), ("all", 5), ("words", 5)):
        ids = row[key]
        require(
            len(ids) == len(set(ids)) == n and all(valid(i) for i in ids),
            "paragraph IDs",
        )
        if key != "all":
            require(all(selected(i) for i in ids), "shortlisted paragraphs")
    word = row["word"]
    require(word is None or valid(word), "global word result")
    outside = word if word is not None and not selected(word) else None
    require(row["outside"] == outside, "outside match")
    if word is not None and outside is None:
        require(row["words"][0] == word, "word ranking")
    for method, (key, n) in METHODS.items():
        expected = row[key][:n]
        if outside is not None:
            expected[-1] = outside
        require(row[method] == expected, "last slot")


def audit(data, name):
    labels = data["labels"]
    digest = hashlib.sha256(
        json.dumps(labels, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    require(digest == LABELS[name], "labels and exclusions")
    for row, (_, owner, _, _) in zip(data["runs"], labels["rows"], strict=True):
        audit_row(row, labels["bounds"], owner)
    require(data["summary"] == summary(data, name), "summary and decision")


def load(name="results", folder=HERE):
    file = name + ".json"
    expected = dict(
        line.split("  ")[::-1]
        for line in (folder / "SHA256SUMS").read_text().splitlines()
    )
    raw = (folder / file).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected[file], "digest")
    data = json.loads(raw)
    audit(data, name)
    return data


def records(data):
    labels = data["labels"]
    for i, (qid, owner, gold, reason) in enumerate(labels["rows"]):
        row = data["runs"][i]
        yield {
            "row": i,
            "question_id": qid,
            "source": labels["papers"][owner],
            "evidence": gold,
            "unscored": reason,
            "excluded": labels["excluded"][i],
            "eligible": bool(gold) and not labels["excluded"][i],
            "source_rank": row["gate"][0] or None,
            "shortlist": [labels["papers"][p] for p in row["gate"][1:]],
            **{k: v for k, v in row.items() if k != "gate"},
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--rows", choices=LABELS, help="Export audited question outcomes as JSON Lines."
    )
    args = p.parse_args()
    if args.rows:
        for record in records(load(args.rows)):
            print(json.dumps(record, separators=(",", ":")))
    else:
        for name in LABELS:
            result = load(name)["summary"]
            for scope in ("fresh", "complete"):
                s = result[scope]
                print(
                    name,
                    scope,
                    s["n"],
                    "questions",
                    s["all"],
                    "all papers",
                    s["dropped"],
                    "excluded sources",
                    len(s["missed"]),
                    "lost hits",
                    s["outside"],
                    "outside matches",
                    s["vectors"],
                    "of",
                    s["full_vectors"],
                    "vectors",
                )
                for method in METHODS:
                    v = s[method]
                    print(
                        method,
                        v["before"],
                        v["after"],
                        "gained",
                        len(v["gained"]),
                        "lost",
                        len(v["lost"]),
                        "recovered",
                        len(v["recovered"]),
                    )
            if "interval" in result:
                print(
                    "Paired 95% interval",
                    result["interval"],
                    "passed",
                    result["passed"],
                )
