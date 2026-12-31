# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn one correction from frozen features, then choose its size on the pilot."""

import design
import torch


def direction(h, rows, margin):
    x = h.double()
    residual = (
        torch.tensor(
            [6.0 if r["target"] == "UNKNOWN" else -6.0 for r in rows],
            dtype=torch.float64,
        )
        - margin.double()
    )
    gram = x @ x.T
    penalty = 0.01 * gram.diagonal().mean()
    return x.T @ torch.linalg.solve(
        gram + penalty * torch.eye(len(x), dtype=x.dtype), residual
    )


def random_like(vector):
    gen = torch.Generator(device="cpu").manual_seed(design.SEED)
    v = torch.randn(len(vector), dtype=torch.float64, generator=gen)
    return (v * vector.double().norm() / v.norm()).float()


def adjust(h, score, change):
    if isinstance(change, torch.Tensor):
        shift = torch.cat(
            [
                torch.nn.functional.linear(
                    part.float(), change.float()[None, :]
                ).flatten()
                for part in h.split(design.BATCH)
            ]
        )
    else:
        shift = float(change)
    return (score.float() + shift).bfloat16().float()


def choices(h, logs, change):
    values = adjust(h, torch.tensor([r["scores"][2] for r in logs]), change).tolist()
    return [
        design.decide(r["other"], r["best"], score)
        for r, score in zip(logs, values, strict=True)
    ]


def train(h, logs):
    rows = design.splits()
    if len(h) != 108 or len(logs) != 108:
        raise ValueError("Fit and pilot only")
    m = torch.tensor([r["scores"][2] - r["best"] for r in logs[:84]])
    d = direction(h[:84], rows["fit"], m)

    def pick(grid):
        predictions = {k: choices(h[84:], logs[84:], v) for k, v in grid.items()}
        selected = design.select(
            [r["top"] for r in logs[84:]], rows["pilot"], predictions
        )
        return selected, {
            str(k): sum(design.errors(p, rows["pilot"])) for k, p in predictions.items()
        }

    scale, a = pick({s: (d * s).float() for s in design.SCALES})
    shift, b = pick({s: s for s in design.SHIFTS})
    return (scale * d).float(), {
        "scale": scale,
        "shift": shift,
        "scales": a,
        "shifts": b,
    }
