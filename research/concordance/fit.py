# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fine-tune a Qwen3 encoder on cached outputs. No model or dataset downloads."""

import argparse
import shutil
from pathlib import Path

import torch
from capture import ENCODER, PIN, TARGET, parts, sha, validate
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn.functional import cross_entropy, linear, normalize

from archive import HERE, compact, digest


def read(cache, name, docs, qs):
    with safe_open(cache / (name + ".safetensors"), framework="pt", device="cpu") as f:
        if f.metadata() != {"encoder": ENCODER, "data": digest([docs, qs])}:
            raise ValueError("Check feature source and ordering.")
        rows = [f.get_tensor(key) for key in ("hidden", "residual", "base")]
    n = len(docs) + len(qs)
    if any(
        t.dtype != torch.float32 or t.shape != (n, w) or not torch.isfinite(t).all()
        for t, w in zip(rows, [3072, 1024, 1024], strict=True)
    ):
        raise ValueError("Invalid features.")
    return rows


def vectors(x, residual, weight, norm):
    """Match Qwen3's last MLP, skip connection, RMSNorm and normalized last-token pooling."""
    h = residual + linear(x, weight)
    return normalize(
        (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)) * norm, dim=1
    )


def train(x, residual, w, norm, n, labels):
    weight = torch.nn.Parameter(w.clone())
    opt = torch.optim.AdamW([weight], lr=0.0004, weight_decay=0.01)
    losses = []
    for step in range(40):
        v = vectors(x, residual, weight, norm)
        loss = cross_entropy(40 * (v[n:] @ v[:n].T), labels)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss.")
        losses.append(loss.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 5 == 4:
            print(step + 1, losses[-1], flush=True)
    return weight.detach().bfloat16(), losses


def run(base, cache, out, threads):
    if (
        out.exists()
        or threads < 1
        or any(out.resolve().is_relative_to(p.resolve()) for p in (base, cache))
    ):
        raise ValueError(
            "Choose positive threads and a new directory outside the inputs."
        )
    validate(base)
    torch.set_num_threads(threads)
    torch.manual_seed(71)
    name, docs, qs = next(parts())
    if name != "train" or len(docs) != 1560 or len(qs) != 3120:
        raise ValueError("Wrong training split.")
    x, r, before = read(cache, name, docs, qs)
    lines = sorted({row["line"] for row in qs})
    address = {k: i for i, k in enumerate(lines)}
    labels = torch.tensor([address[row["line"]] for row in qs])
    weights = load_file(base / "model.safetensors", device="cpu")
    w = weights[TARGET].float()
    norm = weights["norm.weight"].float()
    if weights[TARGET].dtype != torch.bfloat16:
        raise ValueError("Check base dtype.")
    torch.testing.assert_close(vectors(x, r, w, norm), before, atol=2e-6, rtol=1e-5)
    learned, loss = train(x, r, w, norm, len(docs), labels)
    if not torch.isfinite(learned).all() or torch.equal(weights[TARGET], learned):
        raise ValueError("Bad update.")
    weights[TARGET] = learned
    if (
        sha(HERE / "pooling.json")
        != "37bf193fa101f19101bfad9c31d3eb0f786e247b7b1e5cb7f007d730eed1ddbd"
    ):
        raise ValueError("Wrong pooling configuration.")
    out.mkdir()
    for path in PIN["files"]:
        if path != "model.safetensors":
            shutil.copyfile(base / path, out / path)
    (out / "1_Pooling").mkdir()
    shutil.copyfile(HERE / "pooling.json", out / "1_Pooling/config.json")
    save_file(weights, out / "model.safetensors", metadata={"format": "pt"})
    receipt = {
        "model": PIN["repo"],
        "revision": ENCODER,
        "train": digest([docs, qs]),
        "parameter": TARGET,
        "size": learned.numel(),
        "loss": loss,
        "sha256": sha(out / "model.safetensors"),
    }
    (out / "training.json").write_text(compact(receipt) + "\n")
    print(receipt["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("encoder", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=10)
    a = p.parse_args()
    run(a.encoder, a.cache, a.out, a.threads)
