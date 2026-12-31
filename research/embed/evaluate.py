# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score the fixed head on the separate test collection."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from records import digest, records
from train import METHODS, ranks, read, scores
from verify import audit


def evaluate(features, folder):
    torch.set_num_threads(1)
    train = json.loads((folder / "training.json").read_bytes())
    w = load_file(folder / "embed-128.safetensors")["projection"]
    q, d = read(features, "test")
    data = {
        "test": digest(records("test")),
        "encoder": train["encoder"],
        "runs": {k: ranks(scores(k, q, d, w)) for k in METHODS},
    }
    data["summary"] = audit(train, data)
    with (folder / "results.json").open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    evaluate(a.features, a.folder)
