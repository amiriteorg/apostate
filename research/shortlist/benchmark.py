# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare unrestricted passage search with a fixed paper shortlist."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

import prepare
import verify
from features import signature
from search import BM25, candidates, order, rank


def load(path, text):
    with safe_open(path, framework="pt") as f:
        keys = ("questions", "bodies")
        if f.metadata() != {k: signature(text[k]) for k in keys}:
            raise ValueError("Check question and paragraph order.")
        out = []
        for k in keys:
            vec = f.get_tensor(k)
            if (
                vec.shape != (len(text[k]), 384)
                or vec.dtype != torch.float32
                or not torch.isfinite(vec).all()
                or (vec.norm(dim=1) - 1).abs().max() > 1e-4
            ):
                raise ValueError("Expected finite, normalized Granite features.")
            out.append(torch.nn.functional.normalize(vec.double()))
        return out


def outcome(ranked, options, targets):
    original = ranked if options is None else [options[j] for j in ranked]
    best = (
        next((n for n, p in enumerate(original, 1) if p in targets), None)
        if targets
        else None
    )
    return [best, *original[:5]]


def run(text, labels, queries, docs):
    headers = BM25(text["abstracts"])
    lexical = BM25(text["bodies"])
    runs = {k: [] for k in verify.WIDTH}
    gate = []
    for query, (_, owner, gold, _), q in zip(
        text["questions"], labels["rows"], queries, strict=True
    ):
        scores = headers.score(query)
        papers = order(scores)
        gate.append([papers.index(owner) + 1, *papers[:20]] if any(scores) else [0])
        for method in ("all", "one", "five", "twenty"):
            width = verify.WIDTH[method]
            options = candidates(scores, labels["bounds"], width) if width else None
            _, words, combined = rank(query, lexical, docs, q, options)
            runs[method].append(outcome(combined, options, gold))
            if method in ("all", "five"):
                name = "words" if method == "all" else "words5"
                runs[name].append(outcome(words, options, gold))
    data = {"labels": labels, "gate": gate, "runs": runs}
    data.update(verify.results(data))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "features", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new report file.")
    torch.set_num_threads(3)
    text, labels = prepare.inputs(a.source)
    result = run(text, labels, *load(a.features, text))
    verify.audit(result)
    with a.out.open("xb") as f:
        f.write((json.dumps(result, separators=(",", ":")) + "\n").encode())
    for k, s in result["summary"]["fresh"].items():
        print(k, s["retained"], s["top1"], s["top5"], s["top10"], s["comparisons"])
    print(result["interval"], result["passed"])
