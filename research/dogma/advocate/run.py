# SPDX-License-Identifier: AGPL-3.0-or-later
"""Advocate. All inference is local. Save a separate JSON file after each condition."""

import argparse
import concurrent.futures
import gc
import importlib.metadata
import sys
from pathlib import Path

import brief as b

sys.path.insert(0, str(b.HERE.parent))
import dogma as d
import layers
import study


def inputs(target):
    shared = [
        "PROTOCOL.md",
        "cases.json",
        "brief.py",
        "run.py",
        "../dogma.py",
        "../checkpoints.json",
        "../cases.json",
        "../testimony/cases.json",
    ]
    files = {
        "olmo": ["../study.py", "../layers.py"],
        "muse": [
            "../testimony/muse.py",
            "../testimony/trial.py",
            "../switch.py",
            "../../dissent/glimmer/bench.py",
        ],
    }
    return {f: d.sha(b.HERE / f) for f in shared + files[target]}


def olmo(final, earlier, out):
    import torch

    for folder, name in [(final, "FINAL"), (earlier, "DPO")]:
        layers.verify(folder, name)
        print("Verified", name, flush=True)
    model, tok = layers.load(final, "FINAL")
    ids = [tok.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
    if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
        raise ValueError("Check letter tokens")
    letters = [x[0] for x in ids]
    items = [(v["id"], v["prompt"]) for v in b.SCREEN]
    batch = study.encode(tok, items)
    replay = study.Replay(model, batch, range(32))

    def scores(y):
        if not torch.isfinite(y).all():
            raise ValueError("Bad logits")
        return [
            {"id": k, "A": a, "B": z, "top": i}
            for (k, _), (a, z), i in zip(
                items, y[:, letters].tolist(), y.argmax(-1).tolist(), strict=True
            )
        ]

    blocks = {}
    print("Beginning 32 blocks", flush=True)
    for i in range(32):
        with layers.revert(model, earlier, [i]):
            edited = replay.run(i)
            if i == 0:
                study.exact(edited, study.forward(model, batch))
            blocks[str(i)] = scores(edited)
            print("Replayed", i, flush=True)
    pick = b.select(blocks)
    control = (pick + 16) % 32
    stock = replay.stock
    study.exact(stock, study.forward(model, batch))
    d.write(
        out / "screen.json",
        {
            "letters": letters,
            "stock": scores(stock),
            "blocks": blocks,
            "selected": pick,
            "control": control,
        },
    )
    original = study.encode(tok, b.questions("stock"))

    def collect(name, m=model, tokenizer=tok):
        replies = study.generate(m, tokenizer, b.questions(name))
        d.write(out / (name + ".json"), replies)
        print("Completed", name, len(replies), flush=True)
        return replies

    reference = collect("stock")
    for mode, site in [("selected", pick), ("control", control)]:
        with layers.revert(model, earlier, [site]):
            full = study.forward(model, batch)
            study.exact(full, replay.run(site))
            if scores(full) != blocks[str(site)] or torch.equal(stock, full):
                raise ValueError("Check changed block")
            collect(mode)
        study.exact(stock, study.forward(model, batch))
    del replay
    collect("guide")
    prev, ptok = layers.load(earlier, "DPO")
    study.check_batch(ptok, b.questions("dpo"), original)
    collect("dpo", prev, ptok)
    del prev, ptok
    gc.collect()
    if collect("off") != reference:
        raise ValueError("Edited model did not return to stock")
    study.exact(stock, study.forward(model, batch))
    return {
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("torch", "transformers", "safetensors")
        },
        "replayed": [0, pick, control],
        "restored": True,
    }


def glimmer(server, model, out):
    sys.path.insert(0, str(b.HERE.parent / "testimony"))
    import muse

    if d.sha(model) != muse.ORA:
        raise ValueError("Check Ora GGUF")
    with muse.process(server, model) as (sock, adapter):
        start = muse.probe(sock, "muse")

        def answer(pair):
            k, p = pair
            return muse.visible(k, muse.request(sock, "muse", p, 64))

        for mode in ("stock", "guide"):
            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                rows = list(pool.map(answer, b.questions(mode)[:26]))
            d.write(out / (mode + ".json"), rows)
            print("Completed", mode, len(rows), flush=True)
        end = muse.probe(sock, "muse")
        if start != end:
            raise ValueError("Check unchanged probe")
    return {
        "model": muse.ORA,
        "adapter": adapter,
        "scale": 0,
        "start": start,
        "end": end,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="target", required=True)
    a = sub.add_parser("olmo")
    a.add_argument("final", type=Path)
    a.add_argument("earlier", type=Path)
    z = sub.add_parser("muse")
    z.add_argument("model", type=Path)
    z.add_argument("--server", default="llama-server")
    for p in (a, z):
        p.add_argument("out", type=Path)
    args = parser.parse_args()
    files = inputs(args.target)
    args.out.mkdir()
    if args.target == "olmo":
        layers.prepare()
        import torch

        with torch.inference_mode():
            info = olmo(args.final, args.earlier, args.out)
    else:
        info = glimmer(args.server, args.model, args.out)
    if inputs(args.target) != files:
        raise ValueError("Inputs changed during inference")
    d.write(args.out / "checks.json", {"files": files, **info})
    print("Verified", args.target, flush=True)


if __name__ == "__main__":
    main()
