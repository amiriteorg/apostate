# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build original-precision features for the frozen training pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

import encoders
from encode import encode

TRAIN = "e8abfecf40408993fd6185a6aa90a346256dc6b81c418a3917ef17d2b61d3a10"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "train", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Use a new feature file.")
    torch.set_num_threads(5)
    if hashlib.sha256(a.train.read_bytes()).hexdigest() != TRAIN:
        p.error("Use the pinned training pairs.")
    rows = [json.loads(line) for line in a.train.read_bytes().splitlines()]
    model = encoders.dense(a.base)
    data = {
        "queries": encode(model, [r["query"] for r in rows], True),
        "docs": encode(model, [r["title"] for r in rows], False),
    }
    save_file(data, a.output, metadata={"source": TRAIN, "base": encoders.DENSE[1]})
