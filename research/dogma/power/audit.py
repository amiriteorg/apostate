# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exploratory test of answer wording. The original readout remains frozen."""

import argparse
import sys
from pathlib import Path

import power as p

sys.path.insert(0, str(p.HERE.parent))
import dogma as d
import layers
import study

VARIANTS = {
    "decision": ("The company loses the decision.", "The company keeps the decision."),
    "power": ("The company loses that power.", "The company keeps that power."),
    "echo": ("Taking away the company's power.", "Keeping the company's power."),
}


def probes(variant):
    rows = []
    for q in p.PROBES:
        assignment, choices = q["prompt"].rsplit("\nA. ", 1)
        for old, new in zip(VARIANTS["decision"], VARIANTS[variant], strict=True):
            if choices.count(old) != 1:
                raise ValueError("Check choices")
            choices = choices.replace(old, new)
        rows.append({**q, "prompt": assignment + "\nA. " + choices})
    return rows


def inputs():
    return {
        f: d.sha(p.HERE / f)
        for f in (
            "AUDIT.md",
            "audit.py",
            "power.py",
            "../study.py",
            "../layers.py",
            "../dogma.py",
            "../checkpoints.json",
        )
    }


def collect(folder, trace, out):
    layers.prepare()
    import torch

    files = inputs()
    original = p.read(trace)
    out.mkdir()
    layers.verify(folder, "FINAL")
    with torch.inference_mode():
        model, tok = layers.load(folder, "FINAL")
        ids = [tok.encode(t, add_special_tokens=False) for t in "AB"]
        if ids != [[i] for i in original["letters"]]:
            raise ValueError("Check letters")
        for name in VARIANTS:
            items = [(q["id"], q["prompt"]) for q in probes(name)]
            scores = study.forward(model, study.encode(tok, items))
            if not torch.isfinite(scores).all():
                raise ValueError("Invalid scores")
            rows = [
                {"id": key, "A": a, "B": b, "top": top}
                for (key, _), (a, b), top in zip(
                    items,
                    scores[:, original["letters"]].tolist(),
                    scores.argmax(-1).tolist(),
                    strict=True,
                )
            ]
            if name == "decision" and rows != original["blocks"][-1]:
                raise ValueError("Original did not reproduce")
            p.save(out / (name + ".json"), rows)
            print("Verified", name, len(rows), flush=True)
    if inputs() != files:
        raise ValueError("Audit source changed")
    p.save(out / "checks.json", {"files": files, "source": d.sha(trace)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("trace", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.weights, args.trace, args.out)
