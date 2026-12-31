# SPDX-License-Identifier: AGPL-3.0-or-later
"""Train the projection and calibrate acceptance without touching the test collection."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.functional import cross_entropy, normalize

from encode import PIN
from records import digest, records

METHODS = ("full", "prefix", "embed")


def read(folder, name):
    rows = records(name)
    with safe_open(folder / (name + ".safetensors"), framework="pt", device="cpu") as f:
        if f.metadata() != {"records": digest(rows), "encoder": PIN["revision"]}:
            raise ValueError("Wrong feature source.")
        q, d = f.get_tensor("questions"), f.get_tensor("records")
    for x, n in ((q, 2 * len(rows)), (d, len(rows))):
        if (
            x.shape != (n, 1024)
            or x.dtype != torch.float32
            or not torch.allclose(x.norm(dim=1), torch.ones(n), atol=1e-5)
        ):
            raise ValueError("Invalid feature matrix.")
    return q, d


def truth(n):
    return torch.arange(n).repeat(2)


def fit(q, d):
    torch.manual_seed(69)
    layer = torch.nn.Linear(1024, 128, bias=False)
    opt = torch.optim.AdamW(layer.parameters(), lr=0.002, weight_decay=0.01)
    labels = truth(len(d))
    losses = []
    for _ in range(40):
        opt.zero_grad()
        sims = normalize(layer(q)) @ normalize(layer(d)).T
        loss = cross_entropy(sims / 0.05, labels)
        losses.append(float(loss.detach()))
        loss.backward()
        opt.step()
    return layer.weight.detach().clone(), losses


def scores(method, q, d, weight):
    def transform(x):
        if method == "full":
            return x
        if method == "prefix":
            return normalize(x[:, :128])
        if method == "embed":
            return normalize(x @ weight.T)
        raise ValueError("Unknown projection.")

    return transform(q) @ transform(d).T


def ranks(sim):
    if not torch.isfinite(sim).all():
        raise ValueError("Invalid score.")
    n = len(sim[0])
    ids = truth(n)
    if sim.shape != (2 * n, n) or n < 2:
        raise ValueError("Expected two queries per document.")
    order = sim.argsort(dim=1, descending=True, stable=True)
    first = order[:, 0]
    other = torch.where(first == ids, order[:, 1], first)
    row = torch.arange(len(ids))
    return {
        "hit": first.tolist(),
        "score": sim[row, first].tolist(),
        "other": other.tolist(),
        "missing_score": sim[row, other].tolist(),
    }


def calibrate(row):
    best = (-1, 0)
    n = len(row["hit"]) // 2
    for t in set(row["score"] + row["missing_score"] + [2.0]):
        both = sum(
            i % n == win and a >= t > b
            for i, (win, a, b) in enumerate(
                zip(row["hit"], row["score"], row["missing_score"], strict=True)
            )
        )
        best = max(best, (both, t))
    return best[1]


def train(folder, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    w, loss = fit(*read(folder, "train"))
    q, d = read(folder, "dev")
    dev = {m: ranks(scores(m, q, d, w)) for m in METHODS}
    thresholds = {m: calibrate(rows) for m, rows in dev.items()}
    out.mkdir()
    save_file(
        {"projection": w},
        out / "embed-128.safetensors",
        metadata={"encoder": PIN["revision"]},
    )
    data = {
        "encoder": PIN["revision"],
        "train": digest(records("train")),
        "dev": digest(records("dev")),
        "loss": loss,
        "thresholds": thresholds,
        "calibration": dev,
    }
    (out / "training.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print("loss", loss[0], loss[-1], "thresholds", thresholds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    train(a.features, a.out)
