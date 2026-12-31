# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a pair of reversible projections from frozen Muse activations on CPU."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pack
import torch
from safetensors import safe_open
from safetensors.torch import load, load_file

HERE = Path(__file__).resolve().parent


def unit(x):
    n = x.norm()
    if not torch.isfinite(n) or n < 1e-8:
        raise ValueError("Degenerate direction")
    return x / n


def contrast(t, gen):
    if t.shape != (18, 6656) or t.dtype != torch.bfloat16:
        raise ValueError("Wrong features")
    answer, decline, gap = t.double().reshape(6, 3, -1).unbind(1)
    r = unit((decline - answer).mean(0))
    u = unit((gap - answer).mean(0))
    v = torch.randn(6656, generator=gen, dtype=torch.float64)

    def reject(x):
        return unit(x - (x @ u) * u).float()

    return reject(r), reject(v), u, r


def factors(w, d, u):
    a = d @ w.float()
    b = -d
    # Compare against a separately accumulated double-precision projection.
    original = d.double() @ w.double()
    error = (original + (d.double() @ b.double()) * a.double()).norm() / original.norm()
    if not (error < 1e-4 and abs(u @ b.double()) < 1e-6):
        raise ValueError("Unstable projection")
    return (
        a,
        b,
        {
            "relative_error": error.item(),
            "gap_dot": (u @ d.double()).item(),
            "norm_A": float(a.norm()),
        },
    )


def verify(path, h):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != h:
            raise ValueError(f"Different source file {path.name}")


def run(model, features, out):
    if sys.byteorder != "little" or out.exists():
        raise ValueError("Need little endian and a new folder")
    torch.set_num_threads(1)
    pin = json.loads((HERE / "source.json").read_bytes())
    verify(
        features,
        json.loads((features.parent / "capture.json").read_bytes())["features"],
    )
    xs = load_file(features)
    idx = "model.safetensors.index.json"
    verify(model / idx, pin["files"][idx])
    shards = json.loads((model / idx).read_bytes())["weight_map"]
    checked = set()
    gen = torch.Generator().manual_seed(79)
    parts = {"adapter": {}, "random": {}}
    stats = {}
    for i in pack.SITES:
        k = pack.target(i) + ".weight"
        shard = shards[k]
        if shard not in checked:
            verify(model / shard, pin["files"][shard])
            checked.add(shard)
        learned, random, u, r = contrast(xs[str(i)], gen)
        report = {"initial_overlap": float(u @ r)}
        with safe_open(model / shard, framework="pt", device="cpu") as f:
            w = f.get_tensor(k)
            if w.shape != (6656, 19968) or w.dtype != torch.bfloat16:
                raise ValueError("Wrong matrix")
            for tag, d in (("adapter", learned), ("random", random)):
                a, b, report[tag] = factors(w, d, u)
                parts[tag][i, "A"] = a.numpy().tobytes()
                parts[tag][i, "B"] = b.numpy().tobytes()
        stats[str(i)] = report
        print("Checked", i, report["adapter"]["relative_error"], flush=True)
    digests = {}
    out.mkdir()
    for tag, payload in parts.items():
        files = pack.bundle(payload, pin)
        tensors = load(files[pack.PEFT])
        if pack.unpack(files[pack.PEFT]) != payload or len(tensors) != 12:
            raise ValueError("Export mismatch")
        if any(
            tensors[pack.name(i, k)].numpy().tobytes() != v
            for (i, k), v in payload.items()
        ):
            raise ValueError("Altered tensor")
        files["LICENSE"] = (model / "LICENSE").read_bytes()
        pack.write(out / tag, files)
        digests[tag] = {k: pack.sha(v) for k, v in files.items()}
    (out / "fit.json").write_bytes(pack.encode({"blocks": stats, "sha256": digests}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.model, a.features, a.out)
