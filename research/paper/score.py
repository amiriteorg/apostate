# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rank every test paper among all 992 titles and save paired outcomes."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from fit import TEST, WIDTH, features, project, ranks, read


def evaluate(rows, targets, dense, sparse, model):
    test = torch.tensor([rows[i]["featured"] >= TEST for i in targets.tolist()])
    queries = dense["queries"][test]
    docs = dense["docs"]
    labels = targets[test]
    index = project(docs, model, False)
    projected = project(queries, model, True)
    scores = {
        "full": queries @ docs.T,
        "prefix": F.normalize(queries[:, :WIDTH]) @ F.normalize(docs[:, :WIDTH]).T,
        "centered": F.normalize((queries - model["query_mean"])[:, :WIDTH])
        @ F.normalize((docs - model["document_mean"])[:, :WIDTH]).T,
        "paper": projected @ index.T,
        "sparse": sparse["scores"][test],
    }
    # Equal-weight reciprocal rank fusion. No scores fit on these queries.
    scores["hybrid"] = sum(
        (61.0 + scores[k].argsort(descending=True, stable=True).argsort()).reciprocal()
        for k in ("paper", "sparse")
    )
    order = {k: ranks(s, labels) for k, s in scores.items()}
    metrics = {}
    for k, r in order.items():
        metrics[k] = {
            "top1": int((r == 1).sum()),
            "top5": int((r <= 5).sum()),
            "top10": int((r <= 10).sum()),
            "mrr": r.double().reciprocal().mean().item(),
            "gains_vs_prefix": int(((r == 1) & (order["prefix"] > 1)).sum()),
            "losses_vs_prefix": int(((r > 1) & (order["prefix"] == 1)).sum()),
        }
    cases = [
        {
            "id": rows[j]["id"],
            "rank": {k: int(r[i]) for k, r in order.items()},
            "prediction": {
                k: rows[int(s[i].argmax())]["id"] for k, s in scores.items()
            },
        }
        for i, j in enumerate(labels.tolist())
    ]
    return {
        "titles": len(rows),
        "queries": len(cases),
        "metrics": metrics,
        "cases": cases,
    }, index


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("model", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if any((args.model / k).exists() for k in ("results.json", "titles.safetensors")):
        p.error("Use a freshly trained model folder.")
    results, index = evaluate(
        *read(args.folder / "papers.jsonl"),
        features(args.folder / "dense.safetensors"),
        features(args.folder / "sparse.safetensors"),
        load_file(args.model / "paper-128.safetensors"),
    )
    (args.model / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    save_file({"vectors": index}, args.model / "titles.safetensors")
    for k, item in results["metrics"].items():
        print(k, *item.values())
