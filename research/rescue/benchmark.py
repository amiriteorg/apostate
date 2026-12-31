# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare the registered last-slot rule with unchanged rankings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import inputs
import verify
from features import signature
from search import BM25, candidates, order, outside_match, rank, reserve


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


def unrestricted(scores, similarities):
    """Vectorized equivalent of search.fuse for the full-search control."""
    weights = 1.0 / np.arange(61, 61 + len(scores))
    words = np.asarray(scores)
    fused = np.empty_like(weights)
    fused[np.argsort(-words, kind="stable")] = weights
    fused[words == 0] = 0
    fused[np.argsort(-similarities, kind="stable")] += weights
    return np.argsort(-fused, kind="stable")[:5].tolist()


def select(query, header_scores, bounds, lexical, scores, docs, q):
    """The shortlist and the proposed change share one set of vector scores."""
    ids = candidates(header_scores, bounds, 5)
    _, words, combined = rank(query, lexical, docs, q, ids, global_scores=scores)

    def original(rows, n):
        return rows[:n] if ids is None else [ids[i] for i in rows[:n]]

    extra = outside_match(scores, ids)
    short = original(combined, 6)
    word_rows = original(words, 5)
    return {
        "short": short,
        "words": word_rows,
        "word": scores.index(max(scores)) if any(scores) else None,
        "outside": extra,
        "swap": reserve(short, 5, extra),
        "lexical": reserve(word_rows, 5, extra),
        "six": reserve(short, 6, extra),
    }


def run(text, labels, queries, docs):
    headers = BM25(text["abstracts"])
    lexical = BM25(text["bodies"])
    rows = []
    for start in range(0, len(queries), 32):
        # The full comparison is a separate control, never used for selection.
        control = (queries[start : start + 32] @ docs.T).numpy()
        for i, similarities in enumerate(control, start):
            query = text["questions"][i]
            header_scores = headers.score(query)
            scores = lexical.score(query)
            row = select(
                query,
                header_scores,
                labels["bounds"],
                lexical,
                scores,
                docs,
                queries[i],
            )
            papers = order(header_scores)
            owner = labels["rows"][i][1]
            row["gate"] = (
                [papers.index(owner) + 1, *papers[:5]] if any(header_scores) else [0]
            )
            row["all"] = unrestricted(scores, similarities)
            rows.append(row)
        if len(rows) % 256 == 0 or len(rows) == len(queries):
            print(len(rows), "of", len(queries), flush=True)
    return {"labels": labels, "runs": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--replay",
        action="store_true",
        help="Use development questions and their earlier vectors.",
    )
    for name in ("source", "features", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new report file.")
    torch.set_num_threads(3)
    name = "replay" if a.replay else "results"
    text, labels = (inputs.prepare.inputs if a.replay else inputs.inputs)(a.source)
    result = run(text, labels, *load(a.features, text))
    result["summary"] = verify.summary(result, name)
    verify.audit(result, name)
    with a.out.open("xb") as f:
        f.write((json.dumps(result, separators=(",", ":")) + "\n").encode())
    print("Verified", name)
