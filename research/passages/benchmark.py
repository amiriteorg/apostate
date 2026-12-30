# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered source search and supporting passage tests, entirely offline."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from corpus import read
from features import WIDTH, check, fields, signature
from search import BM25, fuse, order


def load(folder, name, text):
    with safe_open(folder / (name + ".safetensors"), framework="pt") as f:
        out = {}
        if f.metadata() != {k: signature(text[k]) for k in fields(name)}:
            raise ValueError(f"Different {name} inputs.")
        for k in fields(name):
            matrix = f.get_tensor(k)
            if (
                matrix.shape != (len(text[k]), WIDTH[name])
                or matrix.dtype != torch.float32
                or not torch.isfinite(matrix).all()
                or (matrix.norm(dim=1) - 1).abs().max() > 1e-4
            ):
                raise ValueError(f"Invalid {name} features.")
            out[k] = matrix
        return out


def compact(values, head, query):
    center = head["query_mean" if query else "document_mean"]
    projection = head["projection"].float() * head["scale"]
    vectors = (values - center) @ projection.T
    peak = vectors.abs().amax(dim=1, keepdim=True)
    return (vectors / torch.where(peak == 0, 1.0, peak) * 127).round().to(torch.int8)


def cosine(q, d):
    return F.normalize(q.double()) @ F.normalize(d.double()).T


def sources(text, labels, models, head):
    targets = [r[1] for r in labels["rows"]]
    result = {}
    for field, key in [
        ("titles", "title"),
        ("abstracts", "abstract"),
        ("whole", "whole"),
    ]:
        bm = BM25(text[field])
        ranked = [order(bm.score(q)) for q in text["questions"]]
        result["bm25_" + key] = [
            [x.index(i) + 1, x[0]] for x, i in zip(ranked, targets, strict=True)
        ]
        if field == "whole":
            break
        for model in ["paper", "gemma", "octen", "granite"]:
            data = models["gemma" if model == "paper" else model]
            q, d = data["questions"], data[field]
            if model == "paper":
                q, d = compact(q, head, True), compact(d, head, False)
            ids = cosine(q, d).argsort(descending=True, stable=True).tolist()
            result[model + "_" + key] = [
                [x.index(i) + 1, x[0]] for x, i in zip(ids, targets, strict=True)
            ]
    return result


def detail(indices, targets):
    gold = set(targets)
    best = (
        next((i for i, k in enumerate(indices, 1) if k in gold), None) if gold else None
    )
    if gold and best is None:
        raise ValueError("Missing annotated evidence.")
    return [best, *indices[:5]]


def evidence(text, labels, granite):
    all_docs = {k: [] for k in ("bm25", "granite", "fusion")}
    known = {k: [] for k in all_docs}
    bm = BM25(text["bodies"])
    matrix = cosine(granite["questions"], granite["bodies"])
    for q, (_, owner, targets, _), vector in zip(
        text["questions"], labels["rows"], matrix, strict=True
    ):
        low, high = labels["bounds"][owner : owner + 2]
        scores = bm.score(q)
        lexical = order(scores)
        dense = order(vector.tolist())
        joint = fuse(scores, lexical, dense)
        for k, ranked in zip(all_docs, [lexical, dense, joint], strict=True):
            all_docs[k].append(detail(ranked, targets))
            known[k].append(detail([j for j in ranked if low <= j < high], targets))
    return all_docs, known


def summary(rows):
    ranks = [r[0] for r in rows if r[0] is not None]
    return {
        "n": len(ranks),
        **{f"top{k}": sum(r <= k for r in ranks) for k in (1, 5, 10)},
        "mrr": sum(1 / r for r in ranks) / len(ranks),
    }


def changes(before, after, cutoff):
    a = {i for i, row in enumerate(before) if row[0] and row[0] <= cutoff}
    b = {i for i, row in enumerate(after) if row[0] and row[0] <= cutoff}
    return {"gained": sorted(b - a), "lost": sorted(a - b)}


def report(text, labels, models, head):
    papers = sources(text, labels, models, head)
    all_docs, known = evidence(text, labels, models["granite"])
    groups = {"papers": papers, "all": all_docs, "known": known}
    scores = {g: {m: summary(r) for m, r in runs.items()} for g, runs in groups.items()}
    paired = {
        "papers": {
            m: changes(papers[m + "_title"], papers[m + "_abstract"], 1)
            for m in ("bm25", "paper", "gemma", "octen", "granite")
        }
    }
    for g in ("all", "known"):
        paired[g] = {
            m: changes(groups[g][m], groups[g]["fusion"], 5)
            for m in ("bm25", "granite")
        }
    a, b = (scores["papers"]["paper_" + k] for k in ("title", "abstract"))
    c = scores["all"]
    decisions = {
        "abstract": b["top1"] > a["top1"] and b["top10"] >= a["top10"],
        "fusion": all(
            c["fusion"]["top5"] > c[m]["top5"] and c["fusion"]["top1"] >= c[m]["top1"]
            for m in ("bm25", "granite")
        ),
    }
    return {
        "labels": labels,
        "rankings": groups,
        "scores": scores,
        "changes": paired,
        "decisions": decisions,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "features", "paper256", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new report path.")
    torch.set_num_threads(3)
    check(a.paper256, "paper256")
    head = load_file(a.paper256 / "paper-256.safetensors")
    text, labels = read(a.source)
    models = {name: load(a.features, name, text) for name in WIDTH}
    data = report(text, labels, models, head)
    with a.out.open("xb") as f:
        f.write((json.dumps(data, separators=(",", ":")) + "\n").encode())
    for name, scores in data["scores"].items():
        print(name, [(k, r["top1"], r["top5"], r["top10"]) for k, r in scores.items()])
    print(data["decisions"])
