# SPDX-License-Identifier: AGPL-3.0-or-later
"""Encode the independent corpus once, without changing its ID or query order."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import encoders
from lit import documents, questions


def signature(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def digest(part):
    return hashlib.sha256(part.numpy().tobytes()).hexdigest()


def encode(model, texts, query, batch=32, cache=None):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = torch.empty(len(texts), 768)
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    size = 32 * batch
    for start in range(0, len(order), size):
        ids = order[start : start + size]
        block = [texts[k] for k in ids]
        if cache:
            path = cache / f"{start}.safetensors"
            key = signature([encoders.DENSE[1], query, batch, block])
            if path.exists():
                with safe_open(path, framework="pt") as f:
                    part = f.get_tensor("rows")
                    if f.metadata() != {
                        "key": key,
                        "digest": digest(part),
                    } or part.shape != (len(ids), 768):
                        raise ValueError(f"Wrong or damaged checkpoint {path}")
                    vectors[ids] = part
                continue
        part = torch.cat(
            [model(block[i : i + batch], query) for i in range(0, len(ids), batch)]
        )
        vectors[ids] = part
        if cache:
            tmp = path.with_suffix(".partial")
            save_file(
                {"rows": part}, tmp, metadata={"key": key, "digest": digest(part)}
            )
            tmp.replace(path)
        print(start + len(ids), len(order), flush=True)
    return vectors


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("lit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--part", choices=(0, 1), type=int, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new feature file.")
    torch.set_num_threads(7)
    model = encoders.dense(args.base)
    docs = documents(args.lit)[args.part :: 2]
    data = {
        "docs": encode(
            model,
            [title for _, title in docs],
            False,
            cache=args.output.with_suffix(".chunks"),
        )
    }
    meta = {"docs": signature(docs), "base": encoders.DENSE[1]}
    if not args.part:
        qs = questions(args.lit)
        data["queries"] = encode(model, [r[1] for r in qs], True)
        meta["queries"] = signature(qs)
    tmp = args.output.with_suffix(".partial")
    save_file(data, tmp, metadata=meta)
    tmp.replace(args.output)
