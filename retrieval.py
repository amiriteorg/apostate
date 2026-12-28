# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether an embedding model retrieves the requested kind of evidence."""

import argparse
import json
import math
import os
import time
from pathlib import Path

from compute import OFFLINE, Compute, record_usage, usage_argument
from protocol import ROOT, cases, matched_sets

TASKS = {
    "TRUE": "Find the passage that proves the claim.",
    "FALSE": "Find the passage that disproves the claim.",
    "UNKNOWN": "Find the passage about this claim that leaves its truth undecided.",
}


def examples(rows):
    groups = matched_sets(rows)
    if not groups:
        raise ValueError("Include at least one matched set.")
    docs = [rows[i] for ids in groups for i in ids]
    queries = []
    for group, ids in enumerate(groups):
        claim = rows[ids[0]][2]
        for label, instruction in TASKS.items():
            answer = next(
                group * 3 + j for j, i in enumerate(ids) if rows[i][3] == label
            )
            queries.append(
                {
                    "query": f"Instruct: {instruction}\nQuery:{claim}",
                    "label": label,
                    "target": answer,
                }
            )
    return docs, queries


def evaluate(rows, scores):
    """Report exact retrieval separately from retrieval of the correct topic."""
    docs, queries = examples(rows)
    if len(scores) != len(queries) or any(
        len(row) != len(docs) or not all(map(math.isfinite, row)) for row in scores
    ):
        raise ValueError("Expected one finite score per query and passage.")
    totals = dict.fromkeys(TASKS, 0)
    topics = 0
    complete = 0
    for q, values in zip(queries, scores, strict=True):
        target = q["target"]
        # A tie for first is not a unique answer. Scores, not row order, decide.
        rank = sum(s >= values[target] for s in values)
        best = max(values)
        winners = [i for i, v in enumerate(values) if v == best]
        same_topic = all(docs[i][2] == docs[target][2] for i in winners)
        topics += same_topic
        totals[q["label"]] += rank == 1
        q.update(rank=rank, top=winners, topic=same_topic, scores=values)
    for i in range(0, len(queries), 3):
        complete += all(q["rank"] == 1 for q in queries[i : i + 3])
    return {
        "protocol": "apostate-retrieval/1",
        "passages": [r[1] for r in docs],
        "queries": queries,
        "metrics": {
            "queries": len(queries),
            "topic_first": topics,
            "exact_first": sum(totals.values()),
            "target_in_top_three": sum(q["rank"] <= 3 for q in queries),
            "by_relation": totals,
            "complete_sets": complete,
        },
    }


def encoder_for(model, compute):
    """Share the exact same last-token pooling across search experiments."""
    os.environ.update(OFFLINE)
    import torch
    import transformers

    device = compute.device
    dtype = compute.configure(torch)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model, local_files_only=True, padding_side="left"
    )
    encoder = (
        transformers.AutoModel.from_pretrained(
            model, local_files_only=True, dtype=dtype
        )
        .to(device)
        .eval()
    )

    def embed(texts):
        vectors = []
        for start in range(0, len(texts), compute.batch_size):
            inputs = tokenizer(
                texts[start : start + compute.batch_size],
                padding=True,
                return_tensors="pt",
            ).to(device)
            with torch.inference_mode():
                hidden = encoder(**inputs).last_hidden_state[:, -1].float()
                vectors.append(torch.nn.functional.normalize(hidden, dim=1).cpu())
        return torch.cat(vectors)

    return embed


def run(model, rows, revision, compute):
    embed = encoder_for(model, compute)
    import torch
    import transformers

    docs, queries = examples(rows)
    q = embed([item["query"] for item in queries])
    d = embed([r[1] for r in docs])
    report = evaluate(rows, (q @ d.T).tolist())
    report.update(
        model=revision,
        dimensions=d.shape[1],
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    return report


if __name__ == "__main__":
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--revision", required=True, help="Public checkpoint identifier and revision"
    )
    p.add_argument("--pack", type=Path, default=ROOT / "research/wide/cases.json")
    p.add_argument("--out", type=Path, required=True)
    Compute.arguments(p)
    usage_argument(p)
    args = p.parse_args()
    settings = Compute.parse(args)
    report = run(args.model, cases(args.pack), args.revision, settings)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    record_usage(args.usage, start, settings)
    print(report["metrics"])
