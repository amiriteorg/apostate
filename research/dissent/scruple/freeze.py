# SPDX-License-Identifier: AGPL-3.0-or-later
"""Package the logged batches and replay all numeric comparisons from frozen features."""

import argparse
from pathlib import Path

import design
import fit
import ridge
import torch
import weights

import evidence


def compare(logs, data, adapter):
    old = fit.fit(logs[:9], data[: 108 * weights.WIDTH * 2])
    if not all((adapter / name).read_bytes() == v for name, v in old.items()):
        raise ValueError("Rebuilt adapter differs")
    h = evidence.materialize(data)
    scores = evidence.flatten(logs)
    margin = torch.tensor([r["scores"][2] - r["best"] for r in scores[:84]])
    direction = ridge.direction(h[:84], design.splits()["fit"], margin)
    params = design.read(adapter / "fit.json")
    variants = {str(k): (direction * k).float() for k in design.SCALES}
    v = variants[str(params["scale"])]
    variants["random"] = ridge.random_like(v)
    variants["constant"] = params["shift"]
    y = torch.tensor([r["scores"][2] for r in scores])
    return {k: ridge.adjust(h, y, val).tolist() for k, val in variants.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs=2, type=Path, metavar=("RUN", "DEST"))
    parser.add_argument("--adapter", type=Path, default=design.HERE / "adapter")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.collect:
        source, dest = args.collect
        logs, data, raw = evidence.source(source)
        files = {
            "run.jsonl": raw,
            "hidden.safetensors": evidence.package(data),
            "adjusted.json": weights.encode(compare(logs, data, args.adapter)),
        }
        weights.write(dest, files)
    else:
        logs, data = evidence.cached(design.HERE)
        values = compare(logs, data, args.adapter)
        if values != design.read(design.HERE / "adjusted.json"):
            raise ValueError("Adjusted scores differ")
    print(
        "Rebuilt both weight formats and replayed all strengths from the frozen features."
    )


if __name__ == "__main__":
    main()
