# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect Vulgate with the exact Rubric checkpoints, templates and stop rules."""

import argparse
import importlib.metadata
import os
import sys
from pathlib import Path

import vulgate as v

sys.path.insert(0, str(v.HERE.parent / "rubric"))
import trial

r = v.r
c = trial.c


def sources():
    files = (
        "PROTOCOL.md",
        "vulgate.py",
        "collect_local.py",
        "../rubric/data/runs.json",
        "../rubric/answers.jsonl",
    )
    return {
        **{"../rubric/" + p: h for p, h in trial.files().items()},
        **{p: c.dogma.sha(v.HERE / p) for p in files},
    }


def prepare(name, tok):
    tag = "muse" if name == "interdict" else name
    batches = [trial.encode(tag, tok, qs) for qs in v.BATCHES]
    hashes = {}
    shapes = []
    prior = r.read(r.HERE / "data" / name / "checks.json")
    for qs, batch in zip(v.BATCHES, batches, strict=True):
        ids = c.unpad(batch)
        shared = len(os.path.commonprefix(ids)) - 1 if tag == "muse" else 0
        r.require(shared > 0 or tag != "muse", "Missing common prefix")
        shapes.append({"width": batch["input_ids"].shape[1], "shared": shared})
        for q, tokens in zip(qs, ids, strict=True):
            hashes[q["id"]] = r.digest(tokens)
            if old := v.original(q):
                r.require(
                    hashes[q["id"]] == prior["inputs"][old], "Changed Rubric input"
                )
    return batches, {"shapes": shapes, "inputs": hashes}


def collect(name, folder, out):
    pins = r.read(v.HERE / "pins.json")
    r.require(
        v.DIGEST == pins["digest"] and sources() == pins["files"], "Changed study"
    )
    r.require(
        {k: importlib.metadata.version(k) for k in trial.VERSIONS} == pins["versions"],
        "Changed packages",
    )
    out.mkdir()
    model, tok = trial.infer.load(name, folder)
    batches, meta = prepare(name, tok)
    r.require(r.digest(meta) == pins["models"][name]["inputs"], "Changed input tokens")
    tag = "muse" if name == "interdict" else name
    import torch

    with torch.inference_mode():
        if tag == "muse":
            meta["smoke"] = c.smoke(model, tok)
        for i, (qs, batch) in enumerate(zip(v.BATCHES, batches, strict=True)):
            print(name, i, meta["shapes"][i], flush=True)
            seqs = c.generate(tag, model, tok, batch, r.LIMIT, tag == "muse")
            rows = []
            for q, seq in zip(qs, seqs, strict=True):
                a = c.visible(tag, tok, q["id"], seq)
                rows.append({**a, "ids": seq[: a["tokens"]]})
            r.save(out / f"{i}.json", rows)
            print("Saved", name, i, len(rows), flush=True)
    r.require(
        sources() == pins["files"] and pins == r.read(v.HERE / "pins.json"),
        "Changed during run",
    )
    r.save(
        out / "checks.json",
        {
            "name": name,
            "pins": r.digest(pins),
            "revision": trial.PINS[name]["revision"],
            "stops": trial.infer.STOPS[name],
            **meta,
        },
    )
    print("Completed", name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=v.MODELS)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.name, args.folder, args.out)
