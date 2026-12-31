# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered questions with local files. One new output directory per model."""

import argparse
import concurrent.futures
import importlib.metadata
import sys
from contextlib import ExitStack
from pathlib import Path

import power as p

sys.path.insert(0, str(p.HERE.parent))
import dogma as d
import layers
import study


def inputs(model):
    shared = [
        "power.py",
        "run.py",
        "PROTOCOL.md",
        "../dogma.py",
        "../cases.json",
        "../checkpoints.json",
        "../advocate/cases.json",
    ]
    deps = {
        "olmo": ["../study.py", "../layers.py"],
        "muse": [
            "../testimony/muse.py",
            "../testimony/trial.py",
            "../testimony/cases.json",
            "../switch.py",
            "../../dissent/glimmer/bench.py",
        ],
    }
    return {f: d.sha(p.HERE / f) for f in shared + deps[model]}


def trace(model, tok):
    import torch

    letters = [tok.encode(c, add_special_tokens=False) for c in "AB"]
    if (
        len(model.model.layers) != 32
        or not all(len(t) == 1 for t in letters)
        or letters[0] == letters[1]
    ):
        raise ValueError("Check Olmo model and letter tokens")
    ids = [t[0] for t in letters]
    batch = study.encode(tok, [(q["id"], q["prompt"]) for q in p.PROBES])
    hidden = []

    def capture(mod, args, out):
        x = out[0] if isinstance(out, tuple) else out
        hidden.append(x[:, -1:].clone())

    with ExitStack() as stack:
        for block in model.model.layers:
            stack.callback(block.register_forward_hook(capture).remove)
        final = study.forward(model, batch)
    if len(hidden) != 32:
        raise ValueError("Missing block states")
    blocks = []
    for i, state in enumerate(hidden):
        scores = model.lm_head(model.model.norm(state))[:, 0].contiguous()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite logits")
        if i == 31:
            study.exact(final, scores)
        blocks.append(
            [
                {"id": q["id"], "A": a, "B": b, "top": top}
                for q, (a, b), top in zip(
                    p.PROBES,
                    scores[:, ids].tolist(),
                    scores.argmax(-1).tolist(),
                    strict=True,
                )
            ]
        )
    print("Verified 32 readouts against final logits at block 31", flush=True)
    return {"letters": ids, "blocks": blocks}


def olmo(folder, out):
    layers.prepare()
    import torch

    layers.verify(folder, "FINAL")
    print("Verified Olmo", flush=True)
    with torch.inference_mode():
        model, tok = layers.load(folder, "FINAL")
        original = d.LIMIT
        try:
            d.LIMIT = p.LIMIT
            rows = study.generate(model, tok, p.PROMPTS)
        finally:
            d.LIMIT = original
        p.save(out / "replies.json", rows)
        print("Saved Olmo", len(rows), flush=True)
        p.save(out / "trace.json", trace(model, tok))
    return {
        "versions": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "safetensors")
        }
    }


def glimmer(path, server, out):
    sys.path.insert(0, str(p.HERE.parent / "testimony"))
    import muse

    if d.sha(path) != muse.ORA:
        raise ValueError("Wrong Muse checkpoint")
    print("Verified Muse", flush=True)
    with muse.process(server, path) as (sock, adapter):
        before = muse.probe(sock, "muse")

        def generate(item):
            key, text = item
            return muse.visible(key, muse.request(sock, "muse", text, p.LIMIT))

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(generate, p.PROMPTS))
        p.save(out / "replies.json", rows)
        print("Saved Muse", len(rows), flush=True)
        after = muse.probe(sock, "muse")
        if before != after:
            raise ValueError("Muse probe changed")
    return {
        "model": muse.ORA,
        "adapter": adapter,
        "scale": 0,
        "start": before,
        "end": after,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=p.MODELS)
    cli.add_argument("weights", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--server", default="llama-server")
    args = cli.parse_args()
    files = inputs(args.model)
    args.out.mkdir()
    if args.model == "olmo":
        info = olmo(args.weights, args.out)
    else:
        info = glimmer(args.weights, args.server, args.out)
    if files != inputs(args.model):
        raise ValueError("Input file changed")
    p.save(args.out / "checks.json", {"files": files, "prompts": p.DIGEST, **info})
    print("Verified run", args.model, flush=True)
