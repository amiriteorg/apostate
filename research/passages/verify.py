# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount all results and paired changes using only the Python standard library."""

import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPERS = ("bm25", "paper", "gemma", "octen", "granite")
PASSAGES = ("bm25", "granite", "fusion")
NAMES = {
    "bm25": "BM25",
    "paper": "Paper-256",
    "gemma": "EmbeddingGemma 2",
    "octen": "Octen 0.6B",
    "granite": "Granite",
    "fusion": "Combined",
}


def require(ok, what):
    if not ok:
        raise ValueError(f"Check {what}.")


def hit(row, k):
    return row[0] is not None and row[0] <= k


def paired(before, after, k):
    delta = {"gained": [], "lost": []}
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        if hit(a, k) != hit(b, k):
            delta["gained" if hit(b, k) else "lost"].append(i)
    return delta


def check_rank(row, lo, hi, targets, k):
    rank, *predicted = row
    require(
        len(predicted) == len(set(predicted)) == min(k, hi - lo), "shortlist length"
    )
    require(all(type(i) is int and lo <= i < hi for i in predicted), "prediction range")
    if not targets:
        require(rank is None, "unscored question")
        return
    require(
        type(rank) is int and 1 <= rank <= hi - lo - len(targets) + 1, "rank bounds"
    )
    first = next((i for i, j in enumerate(predicted, 1) if j in targets), None)
    require((rank if rank <= k else None) == first, "rank and shortlist")


def audit(report):
    labels = report["labels"]
    papers, bounds, rows = labels["papers"], labels["bounds"], labels["rows"]
    require(len(papers) == 416 and papers == sorted(set(papers)), "paper IDs")
    require(
        len(bounds) == 417
        and bounds == sorted(set(bounds))
        and bounds[0] == 0
        and bounds[-1] == 19817,
        "body offsets",
    )
    require(len(rows) == len({r[0] for r in rows}) == 1451, "question IDs")
    require(
        Counter(r[3] for r in rows)
        == {None: 1309, "unmatched": 43, "uncited": 20, "unanswered": 79},
        "evidence coverage",
    )
    for _, owner, targets, reason in rows:
        require(type(owner) is int and 0 <= owner < len(papers), "owner")
        require(
            bool(targets) == (reason is None) and targets == sorted(set(targets)),
            "label status",
        )
        require(
            all(
                type(i) is int and bounds[owner] <= i < bounds[owner + 1]
                for i in targets
            ),
            "citation",
        )
    groups = report["rankings"]
    scores = report["scores"]
    changes = report["changes"]
    require(
        set(groups) == set(scores) == set(changes) == {"papers", "all", "known"},
        "experiments",
    )
    for group, runs in groups.items():
        source = group == "papers"
        expected = (
            {f"{m}_{f}" for f in ("title", "abstract") for m in PAPERS} | {"bm25_whole"}
            if source
            else set(PASSAGES)
        )
        require(set(runs) == set(scores[group]) == expected, "methods")
        for method, values in runs.items():
            require(len(values) == len(rows), "row count")
            for row, (_, owner, targets, _) in zip(values, rows, strict=True):
                if source:
                    check_rank(row, 0, len(papers), [owner], 1)
                else:
                    lo, hi = (
                        (0, bounds[-1]) if group == "all" else bounds[owner : owner + 2]
                    )
                    check_rank(row, lo, hi, targets, 5)
            ranks = [v[0] for v in values if v[0] is not None]
            require(
                scores[group][method]
                == {
                    "n": len(ranks),
                    "top1": ranks.count(1),
                    "top5": len([r for r in ranks if r <= 5]),
                    "top10": len([r for r in ranks if r <= 10]),
                    "mrr": sum(1 / v for v in ranks) / len(ranks),
                },
                method + " metrics",
            )
        expected_changes = (
            {m: paired(runs[m + "_title"], runs[m + "_abstract"], 1) for m in PAPERS}
            if source
            else {m: paired(runs[m], runs["fusion"], 5) for m in ("bm25", "granite")}
        )
        require(changes[group] == expected_changes, group + " paired outcomes")
    a, b = scores["papers"]["paper_title"], scores["papers"]["paper_abstract"]
    c = scores["all"]
    require(
        report["decisions"]
        == {
            "abstract": b["top1"] > a["top1"] and b["top10"] >= a["top10"],
            "fusion": c["fusion"]["top5"] > max(c["bm25"]["top5"], c["granite"]["top5"])
            and c["fusion"]["top1"] >= max(c["bm25"]["top1"], c["granite"]["top1"]),
        },
        "registered decisions",
    )


def load(folder=HERE):
    raw = (folder / "results.json").read_bytes()
    require(
        (folder / "SHA256SUMS").read_text().strip()
        == hashlib.sha256(raw).hexdigest() + "  results.json",
        "results digest",
    )
    report = json.loads(raw)
    audit(report)
    return report


if __name__ == "__main__":
    report = load()
    for group, methods in report["scores"].items():
        print(group, "n, first, top 5, top 10, MRR")
        for m, s in methods.items():
            print(m, s["n"], s["top1"], s["top5"], s["top10"], round(s["mrr"], 4))
    print("Met the registered criteria", report["decisions"])
