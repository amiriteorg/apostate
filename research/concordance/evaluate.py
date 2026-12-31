# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score the actual saved weights against both frozen baselines. No training."""

import argparse
import json
from pathlib import Path

import torch
from capture import TARGET, parts, sha
from fit import read, vectors
from safetensors.torch import load_file
from search import Encoder, bundle, rankings, save
from study import METHODS, analyze

from archive import HERE, build, compact, digest, people


def evaluate(cache, folder, compact_path, out, threads):
    if out.exists() or (folder / "index.safetensors").exists() or threads < 1:
        raise ValueError("Choose new output files and positive threads.")
    torch.set_num_threads(threads)
    model_hash = sha(folder / "model.safetensors")
    if json.loads((folder / "training.json").read_bytes())["sha256"] != model_hash:
        raise ValueError("Check trained model.")
    if (
        sha(compact_path)
        != "fbdc953b9fa094add91aed9dc6e99aedd46a306f95c31e26d7ad97588573382c"
    ):
        raise ValueError("Check compact projection.")
    weights = load_file(folder / "model.safetensors")
    proj = load_file(compact_path)["projection"]
    docs, sets = build(people())
    results = {
        "data": digest([docs, sets]),
        "weights": model_hash,
        "runs": {k: {} for k in METHODS},
    }
    ds = {k: [] for k in METHODS}
    qs = {}
    order = []
    for name, batch, examples in parts():
        x, residual, base = read(cache, name, batch, examples)
        n = len(batch)
        cols = {
            "original": base,
            "compact": torch.nn.functional.normalize(base @ proj.T, dim=1),
            "trained": vectors(
                x, residual, weights[TARGET].float(), weights["norm.weight"].float()
            ),
        }
        order.extend(batch)
        qs[name] = {}
        for key, z in cols.items():
            ds[key].append(z[:n])
            qs[name][key] = z[n:]
    order = {s: i for i, s in enumerate(order)}
    for key in METHODS:
        d = torch.cat(ds[key])[[order[s] for s in docs]]
        for k in ("dev", "test"):
            results["runs"][key][k] = rankings(qs[k][key], d)
        if key == "trained":
            index = d
    # Reopen the exported model with standard Transformers. Use actual held-out inputs.
    m = Encoder(folder, threads)
    idx = list(range(0, len(docs), 56))
    u = m.encode([docs[i] for i in idx])
    v = m.encode([q["query"] for q in sets["test"][::8]], queries=True)
    differences = []
    for actual, previous in [(u, index[idx]), (v, qs["test"]["trained"][::8])]:
        torch.testing.assert_close(actual, previous, atol=5e-6, rtol=1e-4)
        differences.append((actual - previous).abs().max().item())
    results["replay"] = {"rows": len(idx) + len(v), "max_error": max(differences)}
    results["summary"] = analyze(results)
    save(
        folder / "index.safetensors",
        docs,
        index,
        results["summary"]["trained"]["rule"],
        bundle(folder),
    )
    with out.open("x", encoding="utf-8") as f:
        f.write(compact(results) + "\n")
    for k in METHODS:
        s = results["summary"][k]
        print(k, s["rule"], {i: j for i, j in s["local"].items() if i != "passed"})
    print(results["replay"], results["summary"]["recommend"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--compact", type=Path, default=HERE.parent / "embed/embed-128.safetensors"
    )
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    evaluate(a.cache, a.model, a.compact, a.output, a.threads)
