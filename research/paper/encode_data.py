# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a local feature cache for training and evaluation. No downloads."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

import encoders


def chunks(encode, texts):
    return torch.cat([encode(texts[i : i + 16]) for i in range(0, len(texts), 16)])


def cache(path, folder, out, mode):
    if out.exists():
        raise ValueError("Choose a fresh output.")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    queries = [r["query"] for r in rows if r["query"]]
    docs = [r["title"] for r in rows]
    if mode == "dense":
        model = encoders.dense(folder)
        data = {
            "queries": chunks(lambda xs: model(xs, True), queries),
            "docs": chunks(lambda xs: model(xs, False), docs),
        }
        revision = encoders.DENSE[1]
    else:
        q = chunks(encoders.sparse(folder, True), queries)
        d = chunks(encoders.sparse(folder, False), docs)
        data = {"scores": q @ d.T}
        revision = encoders.SPARSE[1]
    print(mode, {k: list(v.shape) for k, v in data.items()})
    save_file(
        data,
        out,
        metadata={
            "source": hashlib.sha256(path.read_bytes()).hexdigest(),
            "revision": revision,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("dense", "sparse"))
    p.add_argument("folder", type=Path)
    p.add_argument("papers", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(6)
    cache(a.papers, a.folder, a.out, a.mode)
