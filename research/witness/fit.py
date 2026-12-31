# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit and choose the final classification layer without reading tests."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from data import HERE
from encode import digest
from metrics import count, decisions, rank, threshold

REG = (0.003, 0.03, 0.3, 3, 30)
PENALTY = (0.25, 0.5, 0.75, 1, 1.5, 2, 3)


def read(folder, split):
    study = folder / "run.json"
    files = json.loads(study.read_bytes())["files"]
    if set(files) != {
        "data.py",
        "witness.py",
        "encode.py",
        "cases.jsonl",
        "base.json",
        "PROTOCOL.md",
    } or any(digest(HERE / name) != sha for name, sha in files.items()):
        raise ValueError("Study or inputs changed")
    path = folder / (split + ".safetensors")
    n = {"fit": 2304, "tune": 384, "test": 654}[split]
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != {"study": digest(study)}:
            raise ValueError("Stale features")
        h = f.get_tensor("features")
        w = f.get_tensor("head")
        lengths = f.get_tensor("lengths")
    if lengths.shape != (n,) or not ((lengths > 0) & (lengths <= 512)).all():
        raise ValueError("Unexpected token counts")
    for x, shape in ((h, (n, 1024)), (w, (2, 1024))):
        if x.shape != shape or x.dtype != torch.bfloat16 or not torch.isfinite(x).all():
            raise ValueError("Invalid features")
    return h, w


def margins(x, head):
    logits = torch.nn.functional.linear(x, head).float()
    return (logits[:, 1] - logits[:, 0]).tolist()


def fit(h, tune):
    x = h.double() / 100
    gram = x.T @ x
    labels = (torch.arange(len(x)) % 3 == 0).double()
    positives = x.T @ labels
    negatives = x.T @ (1 - labels)
    trials = []
    best = None
    for reg in REG:
        M = gram + reg * torch.eye(len(gram), dtype=gram.dtype)
        both = torch.linalg.solve(M, torch.stack([positives, negatives], dim=1))
        for cost in PENALTY:
            w = (both[:, 0] - cost * both[:, 1]).bfloat16()
            head = torch.stack([-w, w])
            stats = count(decisions(margins(tune, head)))
            if best is None or rank(stats) > rank(trials[best[0]]):
                best = len(trials), head
            trials.append({"reg": reg, "penalty": cost, **stats})
    return best, trials


def train(folder, out):
    torch.set_num_threads(2)
    x, head = read(folder, "fit")
    z, other = read(folder, "tune")
    if not torch.equal(head, other):
        raise ValueError("Different controls")
    raw = margins(z, head)
    cut = threshold(raw)
    (index, weights), trials = fit(x, z)
    config = {
        "inputs": {
            p: digest(folder / p)
            for p in ("run.json", "fit.safetensors", "tune.safetensors")
        },
        "cut": cut,
        "stock": count(decisions(raw)),
        "tuned": count(decisions(raw, cut)),
        "index": index,
        "trials": trials,
    }
    out.mkdir()
    save_file({"score.weight": weights}, out / "head.safetensors")
    config["head_sha256"] = digest(out / "head.safetensors")
    (out / "tuning.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Selected on tuning data", trials[index], "Control", cut, config["tuned"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    train(a.features, a.out)
