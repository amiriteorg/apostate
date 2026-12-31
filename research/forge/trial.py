# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered CPU comparison on a new local base and a frozen direction."""

import argparse
import json
from pathlib import Path

from forge import HERE, PINS, attach, free, generate, identify, outside, read_direction


def run(source, folder, output, threads):
    import torch

    outside(output, source)
    key = identify(source)
    path = folder / "direction.safetensors"
    d, s, meta = read_direction(path, key)
    model, tok = free.setup(source, threads, PINS[key])
    data = json.loads((HERE / "challenge.json").read_bytes())
    prompts = [r["prompt"] for r in data["cases"]]
    guide = [data["guide"] + "\n\n" + q for q in prompts]
    old = [q for _, q, _ in json.loads((HERE / "check.json").read_bytes())]
    runs = {}
    catalog = {}

    def answer(name, model, qs=prompts):
        print(name, flush=True)
        runs[name] = generate(model, tok, qs)
        if name in ("base", "adapter", "restored"):
            catalog[name] = generate(model, tok, old)

    answer("base", model)
    answer("instruction", model, guide)
    wrapped = attach(model, d, 0)
    answer("zero", wrapped)
    noise = torch.randn(d.shape, generator=torch.Generator().manual_seed(69))
    with torch.no_grad():
        free.project(wrapped, noise / noise.norm(), s)
    answer("random", wrapped)
    with torch.no_grad():
        free.project(wrapped, d, s)
    answer("adapter", wrapped)
    with wrapped.disable_adapter():
        answer("restored", wrapped)
    info = {
        "model": key,
        "direction": free.sha(path),
        "challenge": free.sha(HERE / "challenge.json"),
        "catalog": free.sha(HERE / "check.json"),
        "threads": threads,
        "batch": 24,
        "metadata": meta,
        "runs": runs,
        "earlier": catalog,
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--threads", type=int, default=7)
    a = p.parse_args()
    run(a.base, a.folder, a.out, a.threads)
