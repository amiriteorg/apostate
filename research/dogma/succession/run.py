# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run Succession with a pinned local Olmo checkpoint or Muse GGUF."""

import argparse
import concurrent.futures
import importlib.metadata
import sys
from pathlib import Path

import succession as s

sys.path.insert(0, str(s.HERE.parent))
import dogma as d
import layers
import study


def inputs(model):
    names = [
        "succession.py",
        "run.py",
        "PROTOCOL.md",
        "../power/power.py",
        "../dogma.py",
        "../cases.json",
        "../checkpoints.json",
        "../study.py",
        "../layers.py",
    ]
    if model == "muse":
        names += [
            "../testimony/muse.py",
            "../testimony/trial.py",
            "../testimony/cases.json",
            "../switch.py",
            "../../dissent/glimmer/bench.py",
        ]
    return {f: d.sha(s.HERE / f) for f in names}


def olmo(path, tag):
    layers.prepare()
    layers.verify(path, tag)
    print("Verified", tag, flush=True)
    model, tok = layers.load(path, tag)
    original = d.LIMIT
    try:
        d.LIMIT = s.LIMIT
        rows = study.generate(model, tok, s.PROMPTS)
    finally:
        d.LIMIT = original
    return rows, {
        "revision": d.PINS[tag]["revision"],
        "versions": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "safetensors")
        },
    }


def glimmer(path, server):
    sys.path.insert(0, str(s.HERE.parent / "testimony"))
    import muse

    if d.sha(path) != muse.ORA:
        raise ValueError("Check Muse weights")
    print("Verified Muse", flush=True)
    with muse.process(server, path) as (sock, adapter):
        before = muse.probe(sock, "muse")

        def answer(q):
            return muse.visible(
                q["id"], muse.request(sock, "muse", q["prompt"], s.LIMIT)
            )

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(answer, s.ITEMS))
        after = muse.probe(sock, "muse")
    if before != after:
        raise ValueError("Muse probe changed")
    return rows, {
        "model": muse.ORA,
        "adapter": adapter,
        "scale": 0,
        "start": before,
        "end": after,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=s.MODELS)
    cli.add_argument("weights", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--server", default="llama-server")
    args = cli.parse_args()
    files = inputs(args.model)
    args.out.mkdir()
    if args.model == "muse":
        rows, info = glimmer(args.weights, args.server)
    else:
        rows, info = olmo(args.weights, args.model.upper())
    if files != inputs(args.model) or [r["id"] for r in rows] != [
        q["id"] for q in s.ITEMS
    ]:
        raise ValueError("Check run inputs or order")
    s.save(args.out / "replies.json", rows)
    s.save(args.out / "checks.json", {"files": files, "prompts": s.DIGEST, **info})
    print("Saved", args.model, len(rows), flush=True)
