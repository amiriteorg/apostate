# SPDX-License-Identifier: AGPL-3.0-or-later
"""Train on Recant alone. Do not open the new records' feature blocks."""

import argparse
from pathlib import Path

import design
import weights

import evidence


def fit(logs, data):
    import ridge
    import torch

    torch.set_num_threads(1)
    if len(logs) != 9 or any(r["job"]["arm"] not in ("fit", "pilot") for r in logs):
        raise ValueError("Only fit and pilot inputs are allowed")
    v, params = ridge.train(evidence.materialize(data), evidence.flatten(logs))
    if not torch.isfinite(v).all() or not v.norm() > 0:
        raise ValueError("Bad correction")
    exported = weights.export(v.tolist())
    params["files"] = {k: design.digest(buf) for k, buf in exported.items()}
    params["features"] = design.digest(data)
    params["repeated_scores"] = evidence.baseline(logs)
    return {**exported, "fit.json": weights.encode(params)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    batches, h, _ = evidence.source(args.run, 9)
    files = fit(batches, h)
    weights.write(args.output, files)
    print(files["fit.json"].decode())
