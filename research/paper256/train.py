# SPDX-License-Identifier: AGPL-3.0-or-later
"""Choose a 256-dimensional projection on early December data, then refit it once."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from encoders import DENSE
from projection import MODEL, WIDTH, cosine, pack, project

TRAIN = "e8abfecf40408993fd6185a6aa90a346256dc6b81c418a3917ef17d2b61d3a10"
DEC = "9408deb09311d17173ed267e21aaf88522424af81fcc18c4977cdc8a48227c24"
CUT = "2026-12-23"
STARTS = ("prefix", "pairs", "scaled")
STEPS = (1, 4, 12)


def source(folder, name, pin):
    blob = (folder / (name + ".jsonl")).read_bytes()
    if hashlib.sha256(blob).hexdigest() != pin:
        raise ValueError(f"Different {name} rows.")
    rows = [json.loads(line) for line in blob.splitlines()]
    targets = torch.tensor([i for i, r in enumerate(rows) if r["query"]])
    with safe_open(folder / (name + ".safetensors"), framework="pt") as f:
        meta = f.metadata() or {}
        if (
            meta.get("source") != pin
            or meta.get("base", meta.get("revision")) != DENSE[1]
        ):
            raise ValueError("Wrong feature source.")
        q, d = f.get_tensor("queries"), f.get_tensor("docs")
    if q.shape != (len(targets), 768) or d.shape != (len(rows), 768):
        raise ValueError("Wrong feature shape.")
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in (q, d)):
        raise ValueError("Expected finite float32 features.")
    return rows, targets, q, d


def initial(q, d, start):
    if start == "prefix":
        return torch.eye(WIDTH, 768)
    if start not in STARTS:
        raise ValueError("Unknown initialization.")
    pairs = F.normalize(q.double()) + F.normalize(d.double())
    pairs -= pairs.mean(0)
    values, axes = torch.linalg.eigh(pairs.T @ pairs / len(pairs))
    w = axes[:, -WIDTH:].T.flip(0)
    # Choose the sign of each eigenvector consistently.
    w = w * w.gather(1, w.abs().argmax(1, keepdim=True)).sign()
    if start == "scaled":
        w = w * values[-WIDTH:].flip(0).clamp_min(1e-12).pow(-0.25)[:, None]
    return w.float().contiguous()


def candidates(queries, docs, start, steps):
    qm, dm = queries.mean(0), docs.mean(0)
    q, d = queries - qm, docs - dm
    w = torch.nn.Parameter(initial(q, d, start))
    opt = torch.optim.AdamW([w], lr=0.0004, weight_decay=0.01)
    labels = torch.arange(len(q))
    for n in range(max(steps) + 1):
        if n in steps:
            yield (
                n,
                {
                    "query_mean": qm,
                    "document_mean": dm,
                    "projection": w.detach().clone(),
                },
            )
        if n == max(steps):
            break
        a, b = F.normalize(q @ w.T), F.normalize(d @ w.T)
        scores = a @ b.T / 0.045
        loss = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()


def validate(head, q, d, targets):
    compressed = pack(head)
    scores = cosine(project(q, compressed, True), project(d, compressed, False))
    order = scores.argsort(descending=True, stable=True)
    ranks = order.argsort().gather(1, targets[:, None]) + 1
    return ranks.double().reciprocal().mean().item()


def fit(folder):
    early, _, q, d = source(folder, "train", TRAIN)
    dec, targets, queries, docs = source(folder, "december", DEC)
    cutoff = sum(r["featured"] < CUT for r in dec)
    dev = int((targets < cutoff).sum())
    if len(early) != 4344 or dev != 444:
        raise ValueError("Unexpected split.")
    # Exclude every later title even from the negative examples.
    queries, targets, docs = queries[:dev], targets[:dev], docs[:cutoff]
    runs = []
    for start in STARTS:
        steps = STEPS if start == "prefix" else (0, *STEPS)
        for n, head in candidates(q, d, start, steps):
            mrr = validate(head, queries, docs, targets)
            runs.append({"start": start, "steps": n, "mrr": mrr})
            print(start, n, round(mrr, 6), flush=True)
    best = max(runs, key=lambda r: r["mrr"])
    _, model = next(
        candidates(
            torch.cat([q, queries]),
            torch.cat([d, docs[targets]]),
            best["start"],
            (best["steps"],),
        )
    )
    return model, {
        "fit": len(q),
        "development": dev,
        "refit": len(q) + dev,
        "candidates": runs,
        "selected": best,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new fit folder.")
    torch.set_num_threads(1)
    model, log = fit(a.data)
    a.out.mkdir()
    save_file(model, a.out / "float.safetensors")
    save_file(pack(model), a.out / MODEL)
    (a.out / "training.json").write_text(json.dumps(log, indent=2) + "\n")
    print("Selected", log["selected"])
