# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make a reusable three-vector basis from six Muse replies. No gradient updates."""

import argparse
import json
import sys
from pathlib import Path

import capture
import torch
import weights
from safetensors import safe_open
from safetensors.torch import load
from weights import pack


def unit(x):
    length = x.norm()
    if not torch.isfinite(length) or length < 1e-8:
        raise ValueError("Unusable contrast")
    return x / length


def directions(observed, old, gen):
    """Exclude six evidence-gap contrasts and both differences between good replies."""
    refusal, first, second = observed.double().reshape(2, 3, -1).unbind(1)
    proof, _, gap = old.double().reshape(6, 3, -1).unbind(1)
    anchors = torch.cat((gap - proof, first - second))
    q, r = torch.linalg.qr(anchors.T, mode="reduced")
    if q.shape[1] != 8 or r.diag().abs().min() < 1.0e-7:
        raise ValueError("Degenerate anchors")

    def clean(x):
        return unit(x - q @ (q.T @ x))

    contrasts = refusal - (first + second) / 2
    left, right = map(clean, contrasts)
    rnd = clean(torch.randn(left.shape, dtype=torch.float64, generator=gen))
    return (left, right, rnd), q


def projection(w, d):
    return {"A": (d @ w.double()).float(), "B": -d.float()}


def check(w, q, payloads, i):
    metrics = {}
    for mode, parts in payloads.items():
        a, b = (
            torch.tensor(weights.floats(parts[i, k]), dtype=torch.float64)
            for k in ("A", "B")
        )
        metrics[mode] = float(a.norm() * b.norm())
        overlap = float((q.T @ unit(b)).abs().max())
        if overlap > 1e-6:
            raise ValueError("Lost an anchor")
        if mode == "edit":
            row = unit(b) @ w.double()
            residual = float((row + b.norm() * a).norm() / row.norm())
            if not residual < 1e-5:
                raise ValueError("Incomplete removal")
            metrics["residual"] = residual
        metrics[mode + "_overlap"] = overlap
    if not abs(metrics["control"] / metrics["edit"] - 1) < 1e-6:
        raise ValueError("Mismatched control")
    return metrics


def inputs(folder):
    meta = json.loads((folder / "capture.json").read_bytes())
    raw = (folder / "observed.safetensors").read_bytes()
    old = (capture.GLIMMER / "features.safetensors").read_bytes()
    if (capture.digest(raw), capture.digest(old), meta["rows"]) != (
        meta["features"],
        capture.ANCHORS,
        [r["review_id"] for r in capture.pairs()],
    ):
        raise ValueError("Wrong feature set")
    xs, ys = load(raw), load(old)
    for tables, n in ((xs, 6), (ys, 18)):
        if set(tables) != set(map(str, pack.SITES)) or any(
            t.shape != (n, 6656)
            or t.dtype != torch.bfloat16
            or not torch.isfinite(t).all()
            for t in tables.values()
        ):
            raise ValueError("Invalid features")
    return xs, ys


def fit(model, features, out):
    if out.exists() or sys.byteorder != "little":
        raise ValueError("Use a new folder and a little-endian CPU")
    torch.set_num_threads(1)
    xs, ys = inputs(features)
    pin = json.loads((capture.GLIMMER / "source.json").read_bytes())
    checked = set()

    def verify(name):
        import hashlib

        if name not in checked:
            with (model / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != pin["files"][name]:
                    raise ValueError("Wrong base file " + name)
            checked.add(name)

    idx = "model.safetensors.index.json"
    verify(idx)
    shards = json.loads((model / idx).read_bytes())["weight_map"]
    gen = torch.Generator().manual_seed(82)
    basis = {k: {} for k in weights.BASIS}
    blocks = {}
    anchors = {}
    paths = {}
    matrices = {}
    try:
        for i in pack.SITES:
            key = pack.target(i) + ".weight"
            file = shards[key]
            verify(file)
            if file not in paths:
                paths[file] = safe_open(model / file, framework="pt", device="cpu")
            w = matrices[i] = paths[file].get_tensor(key)
            if w.shape != (6656, 19968) or w.dtype != torch.bfloat16:
                raise ValueError("Invalid down projection")
            ds, anchors[i] = directions(xs[str(i)], ys[str(i)], gen)
            for name, d in zip(weights.BASIS, ds, strict=True):
                for k, v in projection(w, d).items():
                    basis[name][i, k] = v.numpy().tobytes()
            blocks[i] = {"cosine": float(ds[0] @ ds[1])}
            print("Projected", i, flush=True)
        payloads = weights.combine(basis)
        for i in pack.SITES:
            blocks[i].update(check(matrices[i], anchors[i], payloads, i))
    finally:
        paths.clear()
    out.mkdir()
    raw = {
        name + ".safetensors": pack.bundle(part, pin)[pack.PEFT]
        for name, part in basis.items()
    }
    pack.write(out / "basis", raw)
    hashes = {"basis/" + k: pack.sha(v) for k, v in raw.items()}
    for mode, parts in payloads.items():
        files = weights.bundle(parts, pin, mode)
        tensors = load(files[pack.PEFT])
        if pack.unpack(files[pack.PEFT]) != parts or any(
            tensors[pack.name(i, k)].numpy().tobytes() != v
            for (i, k), v in parts.items()
        ):
            raise ValueError("Export mismatch")
        files["LICENSE"] = (capture.GLIMMER / "adapter/LICENSE").read_bytes()
        pack.write(out / mode, files)
        hashes.update({mode + "/" + k: pack.sha(v) for k, v in files.items()})
    (out / "fit.json").write_bytes(pack.encode({"blocks": blocks, "sha256": hashes}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    fit(a.base, a.features, a.out)
