# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the registered Testimony study using two pinned local Olmo checkpoints."""

import argparse
import gc
import importlib.metadata
import sys
from contextlib import nullcontext
from pathlib import Path

import trial as t

sys.path.insert(0, str(t.HERE.parent))
import dogma as d
import layers
import study


def inputs():
    files = [
        "run.py",
        "trial.py",
        "cases.json",
        "PROTOCOL.md",
        "../checkpoints.json",
        "../dogma.py",
        "../study.py",
        "../layers.py",
        "../cases.json",
    ]
    return {f: d.sha(t.HERE / f) for f in files}


def run(final, dpo, out):
    import torch

    for folder, stage in ((dpo, "DPO"), (final, "FINAL")):
        layers.verify(folder, stage)
    print("Both source checkpoints verified", flush=True)
    model, tok = layers.load(final, "FINAL")
    check = study.encode(tok, t.requests("stock")[:2])
    original = study.forward(model, check)
    stock_inputs = study.encode(tok, t.requests("stock"))
    rows = {}

    def generate(m, tokenizer, tag):
        items = t.requests(tag)
        replies = study.generate(m, tokenizer, items[:40]) + study.generate(
            m, tokenizer, items[40:]
        )
        t.results(replies)
        d.write(out / (tag + ".json"), replies)
        rows[tag] = replies
        print("Completed", tag, len(replies), flush=True)

    for name in t.MODES:
        if name == "earlier":
            earlier, etok = layers.load(dpo, "DPO")
            study.check_batch(etok, t.requests(name), stock_inputs)
            generate(earlier, etok, name)
            del earlier
            gc.collect()
            continue
        selected = t.EDITS.get(name)
        with layers.revert(model, dpo, selected) if selected else nullcontext():
            if selected and torch.equal(original, study.forward(model, check)):
                raise ValueError(f"No change in probe logits for {name}")
            generate(model, tok, name)
        study.exact(original, study.forward(model, check))
    t.decision(rows)
    print("Restored every probe logit and reproduced all stock replies", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("final", "dpo", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    layers.prepare()
    import torch

    pins = inputs()
    versions = {
        k: importlib.metadata.version(k)
        for k in ("torch", "transformers", "safetensors")
    }
    with torch.inference_mode():
        run(args.final, args.dpo, args.out)
    if pins != inputs():
        raise ValueError("Inputs changed during run")
    d.write(
        args.out / "checks.json",
        {
            "files": pins,
            "versions": versions,
            "edits": t.EDITS,
            "probe_changed": True,
            "restored": True,
        },
    )


if __name__ == "__main__":
    main()
