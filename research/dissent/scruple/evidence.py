# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bind a trace to this design before decoding any feature vectors."""

import json
import math
from pathlib import Path

import collect
import design
import weights


def check(rows):
    if len(rows) != design.BATCH:
        raise ValueError("Wrong batch size")
    for r in rows:
        other = r["other"]
        top = r["top"]
        s = r["scores"]
        b = r["best"]
        if (
            type(other) is not int
            or type(top) is not int
            or other == design.UNKNOWN
            or not 0 <= other < design.VOCAB
            or len(s) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in [b, *s])
            or max(s[:2]) > b
            or (other in design.IDS and b != s[design.IDS.index(other)])
            or top != design.decide(other, b, s[2])
        ):
            raise ValueError("Invalid next-token evidence")


def validate(raw, features, *, count=23):
    if not raw.endswith(b"\n"):
        raise ValueError("Incomplete trace")
    meta, *logs = map(json.loads, raw.splitlines())
    if meta != {"revision": design.switch.PIN["revision"], "files": collect.pin()}:
        raise ValueError("Different run")
    if (
        design.WIDTH,
        design.VOCAB,
        design.UNKNOWN,
        design.switch.PIN["revision"],
        design.switch.PIN["repo"],
    ) != (weights.WIDTH, weights.VOCAB, weights.INDEX, weights.REVISION, weights.BASE):
        raise ValueError("Incompatible model")
    if len(logs) != count:
        raise ValueError("Wrong number of batches")
    blocks = []
    for i, ((job, prompts), r) in enumerate(
        zip(list(design.jobs())[:count], logs, strict=True)
    ):
        if (
            r["job"] != job
            or len(r["inputs"]) != len(prompts)
            or not all(type(v) is int and 0 < v <= 512 for v in r["inputs"])
        ):
            raise ValueError("Changed inputs")
        if (
            len(r["logits"]) != 64
            or len(bytes.fromhex(r["logits"])) != 32
            or not all(0 < r[k] < 1e10 for k in ("peak_kib", "seconds", "load"))
        ):
            raise ValueError("Check batch record")
        check(r["rows"])
        block = features(i)
        if (
            len(block) != design.BATCH * design.WIDTH * 2
            or design.digest(block) != r["features"]
        ):
            raise ValueError("Changed features")
        blocks.append(block)
    return logs, b"".join(blocks)


def flatten(logs):
    return [r for l in logs for r in l["rows"]]


def source(folder, count=23):
    folder = Path(folder)
    raw = (folder / "run.jsonl").read_bytes()
    if count != 23:
        raw = b"".join(raw.splitlines(keepends=True)[: count + 1])
    logs, data = validate(
        raw, lambda i: (folder / f"{i:02}.bf16").read_bytes(), count=count
    )
    return logs, data, raw


def cached(folder):
    folder = Path(folder)
    raw = (folder / "run.jsonl").read_bytes()
    tensor = (folder / "hidden.safetensors").read_bytes()
    n = 2 * design.WIDTH * design.BATCH
    data = tensor[-23 * n :]
    if package(data) != tensor:
        raise ValueError("Invalid feature file")
    return validate(raw, lambda i: data[i * n : (i + 1) * n])


def package(data):
    return weights.tensors([("hidden", "BF16", [276, design.WIDTH], data)])


def materialize(data):
    import torch

    h = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(
        -1, design.WIDTH
    )
    if not torch.isfinite(h).all():
        raise ValueError("Non-finite features")
    return h


def baseline(logs):
    _, *old = map(json.loads, (design.RECANT / "qwen.jsonl").read_bytes().splitlines())
    return [r["logits"] == q["logits"] for r, q in zip(logs[:3], old[:3], strict=True)]
