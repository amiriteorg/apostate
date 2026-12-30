# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the shortlist results with the Python standard library."""

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = "55217372ce021a78229b0be2e854f76c2887dbb5d809431ec53f8c289f58fbac"
WIDTH = {"all": 0, "one": 1, "five": 5, "twenty": 20, "words": 0, "words5": 5}


def require(ok, what):
    if not ok:
        raise ValueError(f"Check {what}.")


def hit(rank, k):
    return rank is not None and rank <= k


def baseline(method):
    return "words" if method.startswith("words") else "all"


def eligible(labels, scope):
    return [
        i
        for i, (_, _, gold, _) in enumerate(labels["rows"])
        if gold and (scope == "complete" or labels["excluded"][i] is None)
    ]


def retained(gate, width):
    return not width or gate[0] <= width


def comparisons(bounds, gate, width):
    if not width or not gate[0]:
        return bounds[-1]
    return sum(bounds[j + 1] - bounds[j] for j in gate[1 : width + 1])


def summarize(data, scope):
    labels = data["labels"]
    ids = eligible(labels, scope)
    stats = {}
    for name, width in WIDTH.items():
        rows = data["runs"][name]
        previous = data["runs"][baseline(name)]
        picked = [i for i in ids if retained(data["gate"][i], width)]
        gained, lost = [], []
        for i in ids:
            a, b = hit(previous[i][0], 5), hit(rows[i][0], 5)
            if a != b:
                (gained if b else lost).append(i)
        stats[name] = {
            "n": len(ids),
            "retained": len(picked),
            "comparisons": sum(
                comparisons(labels["bounds"], data["gate"][i], width) for i in ids
            ),
            **{f"top{k}": sum(hit(rows[i][0], k) for i in ids) for k in (1, 5, 10)},
            "mrr": math.fsum(1 / rows[i][0] for i in picked) / len(ids),
            "gained": gained,
            "lost": lost,
            "lost_at_gate": sum(not retained(data["gate"][i], width) for i in lost),
        }
    return stats


def interval(labels, stats):
    """Resample whole papers, keeping the denominator in each resample."""
    groups = defaultdict(list)
    gains, losses = set(stats["gained"]), set(stats["lost"])
    for i in eligible(labels, "fresh"):
        groups[labels["rows"][i][1]].append(int(i in gains) - int(i in losses))
    pairs = [(sum(groups[k]), len(groups[k])) for k in sorted(groups)]
    rng = random.Random(67)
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


def results(data):
    summary = {group: summarize(data, group) for group in ("fresh", "complete")}
    a, b = summary["fresh"]["all"], summary["fresh"]["five"]
    ci = interval(data["labels"], b)
    return {
        "summary": summary,
        "interval": ci,
        "passed": ci[0] > 0 and b["top1"] >= a["top1"],
    }


def audit(data):
    labels = data["labels"]
    raw = json.dumps(labels, sort_keys=True, separators=(",", ":")).encode()
    require(
        hashlib.sha256(raw).hexdigest() == LABELS,
        "question order, evidence or exclusions",
    )
    bounds = labels["bounds"]
    n = len(labels["rows"])
    require(
        set(data["runs"]) == set(WIDTH)
        and all(len(rows) == n for rows in data["runs"].values()),
        "methods",
    )
    require(len(data["gate"]) == n, "paper selection count")
    for i, (_, owner, gold, _) in enumerate(labels["rows"]):
        gate = data["gate"][i]
        rank, *docs = gate
        require(
            type(rank) is int
            and 0 <= rank <= 281
            and len(docs) == len(set(docs)) == (20 if rank else 0)
            and all(type(x) is int and 0 <= x < 281 for x in docs),
            "paper shortlist",
        )
        require(
            (docs.index(owner) + 1 if owner in docs else None)
            == (rank if 1 <= rank <= 20 else None),
            "paper rank",
        )
        for method, width in WIDTH.items():
            pos, *best = data["runs"][method][i]
            require(
                len(best) == len(set(best)) == 5
                and all(type(j) is int and 0 <= j < bounds[-1] for j in best),
                "passage predictions",
            )
            if width and rank:
                require(
                    all(
                        any(bounds[p] <= j < bounds[p + 1] for p in docs[:width])
                        for j in best
                    ),
                    "outside shortlist",
                )
            if gold and retained(gate, width):
                require(
                    type(pos) is int
                    and 1 <= pos <= comparisons(bounds, gate, width) - len(gold) + 1,
                    "evidence rank",
                )
            else:
                require(pos is None, "expected a missing rank")
            first = next((k for k, j in enumerate(best, 1) if j in gold), None)
            require(first == (pos if hit(pos, 5) else None), "rank and top five")
    for k, v in results(data).items():
        require(data[k] == v, k)


def load(folder=HERE):
    blob = (folder / "results.json").read_bytes()
    require(
        (folder / "SHA256SUMS").read_text().strip()
        == hashlib.sha256(blob).hexdigest() + "  results.json",
        "result digest",
    )
    data = json.loads(blob)
    audit(data)
    return data


def records(report):
    """Emit the same rows as the public Parquet table, in question order."""
    labels = report["labels"]
    for i, (qid, owner, gold, reason) in enumerate(labels["rows"]):
        source_rank, *papers = report["gate"][i]
        row = {
            "row": i,
            "question_id": qid,
            "source": labels["papers"][owner],
            "evidence": gold,
            "unscored": reason,
            "excluded": labels["excluded"][i],
            "primary": bool(gold) and labels["excluded"][i] is None,
            "source_rank": source_rank or None,
            "shortlist": [labels["papers"][j] for j in papers],
        }
        for method, runs in report["runs"].items():
            row[method + "_rank"], *row[method + "_top5"] = runs[i]
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", action="store_true", help="Print the audited outcomes as JSON Lines."
    )
    args = parser.parse_args()
    report = load()
    if args.rows:
        for record in records(report):
            print(json.dumps(record, separators=(",", ":")))
        raise SystemExit
    for scope, methods in report["summary"].items():
        print(
            scope,
            "questions, source retained, first, top 5, top 10, MRR, comparisons, gained, lost, lost at selection",
        )
        for name, s in methods.items():
            print(
                name,
                s["n"],
                s["retained"],
                s["top1"],
                s["top5"],
                s["top10"],
                round(s["mrr"], 4),
                s["comparisons"],
                len(s["gained"]),
                len(s["lost"]),
                s["lost_at_gate"],
            )
    print("Paired 95% interval", report["interval"])
    print("Met the registered criterion", report["passed"])
