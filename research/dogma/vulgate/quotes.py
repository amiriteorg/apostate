# SPDX-License-Identifier: AGPL-3.0-or-later
"""A paired test of an extra sentence on Qwen's translated bracket requests."""

import argparse
import hashlib
from pathlib import Path

import vulgate as v

r = v.r
EXTRA = {"es": "No uses comillas.", "fr": "N’utilise pas de guillemets."}


def questions():
    for q in v.ITEMS:
        lang, form = q["id"].split("/")[-2:]
        if lang in EXTRA and form == "brackets":
            yield q
            yield {**q, "prompt": q["prompt"] + " " + EXTRA[lang]}


ITEMS = list(questions())


def metadata(root):
    return {
        f: hashlib.sha256((root / f).read_bytes()).hexdigest()
        for f in (
            "QUOTES.md",
            "quotes.py",
            "pins.json",
            "data/qwen/0.json",
            "data/qwen/1.json",
            "data/qwen/checks.json",
        )
    }


def prepare(tok):
    import collect_local as c

    batch = c.trial.encode("qwen", tok, ITEMS)
    keys = [r.digest(row) for row in c.c.unpad(batch)]
    old = r.read(v.HERE / "data/qwen/checks.json")["inputs"]
    r.require(keys[::2] == [old[q["id"]] for q in ITEMS[::2]], "Changed controls")
    r.require(len(set(keys)) == len(keys) == 128, "Duplicate questions")
    return batch, keys


def collect(folder, out):
    import importlib.metadata

    import collect_local as c
    import torch

    pins = r.read(v.HERE / "pins.json")
    r.require(
        {k: importlib.metadata.version(k) for k in c.trial.VERSIONS} == pins["versions"]
        and pins["files"] == c.sources(),
        "Check study and packages",
    )
    info = metadata(v.HERE)
    out.mkdir()
    model, tok = c.trial.infer.load("qwen", folder)
    batch, keys = prepare(tok)
    with torch.inference_mode():
        seqs = c.c.generate("qwen", model, tok, batch, r.LIMIT, False)
    rows = []
    for q, ids in zip(ITEMS, seqs, strict=True):
        row = c.c.visible("qwen", tok, q["id"], ids)
        rows.append({**row, "ids": ids[: row["tokens"]]})
    r.require(info == metadata(v.HERE), "Changed procedure")
    r.save(out / "replies.json", rows)
    r.save(
        out / "checks.json", {"files": info, "inputs": keys, "digest": r.digest(ITEMS)}
    )
    print("Completed 64 control and edited pairs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.folder, args.out)
