# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn a paired 128-dimensional text projection using earlier paper titles only."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

DATA = "9408deb09311d17173ed267e21aaf88522424af81fcc18c4977cdc8a48227c24"
DEV = "2026-12-18"
TEST = "2026-12-23"
WIDTH = 128


def read(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA:
        raise ValueError("This run requires the December 2026 snapshot.")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    targets = torch.tensor([i for i, r in enumerate(rows) if r["query"]])
    dates = [r["featured"] for r in rows]
    if dates != sorted(dates) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid dates or duplicate paper.")
    return rows, targets


def features(path):
    with safe_open(path, framework="pt") as f:
        if f.metadata()["source"] != DATA:
            raise ValueError("Feature cache belongs to another snapshot.")
        return {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118


def ranks(scores, targets):
    # Stable ties follow the date and ID order of the titles.
    if len(targets) != len(scores) or not torch.isfinite(scores).all():
        raise ValueError("Invalid scores.")
    return (
        scores.argsort(descending=True, stable=True)
        .argsort()
        .gather(1, targets[:, None])
        .flatten()
        + 1
    )


def project(batch, model, query):
    center = model["query_mean" if query else "document_mean"]
    return F.normalize((batch - center) @ model["projection"].T, dim=1)


def train(q, d, steps):
    if len(q) != len(d) or q.shape[1] != 768:
        raise ValueError("Use paired 768-dimensional vectors.")
    w = torch.nn.Parameter(torch.eye(WIDTH, 768))
    opt = torch.optim.AdamW([w], lr=0.002, weight_decay=0.01)
    head = {"document_mean": d.mean(0), "query_mean": q.mean(0)}
    labels = torch.arange(len(q))
    for _ in range(steps):
        a, b = (
            F.normalize((x - center) @ w.T, dim=1)
            for x, center in [(q, head["query_mean"]), (d, head["document_mean"])]
        )
        scores = a @ b.T / 0.045
        loss = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {**head, "projection": w.detach()}


def fit(rows, targets, values):
    dev, cut = (sum(r["featured"] < date for r in rows) for date in (DEV, TEST))
    n, m = (int((targets < end).sum()) for end in (dev, cut))
    docs = values["docs"][:cut]
    queries = values["queries"][:m]
    paired = docs[targets[:m]]
    validation = {}
    for steps in (1, 4, 12, 32):
        head = train(queries[:n], paired[:n], steps)
        scores = project(queries[n:], head, True) @ project(docs, head, False).T
        r = ranks(scores, targets[n:m])
        validation[steps] = r.double().reciprocal().mean().item()
    best = max(validation, key=validation.get)
    return train(queries, paired, best), {
        "validation_mrr": validation,
        "steps": best,
        "fit": n,
        "validation": m - n,
        "refit": m,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Use a new directory.")
    torch.set_num_threads(1)
    model, log = fit(
        *read(a.folder / "papers.jsonl"), features(a.folder / "dense.safetensors")
    )
    a.output.mkdir()
    save_file(model, a.output / "paper-128.safetensors")
    (a.output / "training.json").write_text(json.dumps(log, indent=2) + "\n")
    print(log)
