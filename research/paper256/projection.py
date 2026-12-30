# SPDX-License-Identifier: AGPL-3.0-or-later
"""Project frozen vectors and search one block of signed bytes at a time."""

from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WIDTH = 256
MODEL = "paper-256.safetensors"


def quantize(rows):
    if not torch.isfinite(rows).all():
        raise ValueError("Nonfinite input.")
    peak = rows.abs().amax(dim=1, keepdim=True)
    safe = torch.where(peak == 0, 1.0, peak)
    return (rows / safe * 127).round().to(torch.int8), safe / 127


def pack(head):
    codes, scale = quantize(head["projection"])
    return {**head, "projection": codes, "scale": scale}


def project(values, head, query):
    center = head["query_mean" if query else "document_mean"]
    weight = head["projection"]
    if "scale" in head:
        weight = weight.float() * head["scale"]
    vectors = (values - center) @ weight.T
    if "scale" in head:
        return quantize(vectors)[0]
    return F.normalize(vectors)


def cosine(queries, docs):
    """Integer products and sums are exact for 256 signed bytes in float32."""
    q, d = queries.float(), docs.float()
    scores = (q @ d.T).double()
    return (
        scores
        / q.square().sum(1, keepdim=True).clamp_min(1).double().sqrt()
        / d.square().sum(1).clamp_min(1).double().sqrt()
    )


def scan(query, rows, count, limit, block=4096):
    """Select the best rows by cosine, keeping original order for exact ties."""
    if (
        query.shape != (1, WIDTH)
        or query.dtype != torch.int8
        or limit < 1
        or count < 1
        or block < 1
    ):
        raise ValueError("Expected one int8 query and positive counts.")
    best = []
    for i in range(0, count, block):
        part = rows[i : min(count, i + block)]
        if part.dtype != torch.int8 or part.shape != (min(block, count - i), WIDTH):
            raise ValueError("Wrong document vectors.")
        scores = cosine(query, part)[0]
        idx = scores.argsort(descending=True, stable=True)[:limit]
        best.extend((float(scores[j]), i + j) for j in idx.tolist())
        best.sort(key=lambda r: -r[0])
        del best[limit:]
    return best
