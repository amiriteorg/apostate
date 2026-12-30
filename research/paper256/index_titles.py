# SPDX-License-Identifier: AGPL-3.0-or-later
"""Create the public 5,336-title index using the pinned full-size embeddings."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from paper import digest, metadata, store
from projection import MODEL, project
from train import DEC, TRAIN, source


def build(data, folder):
    weights = folder / MODEL
    head = load_file(weights)
    records = []
    vectors = []
    for name, pin in (("train", TRAIN), ("december", DEC)):
        rows, _, _, docs = source(data, name, pin)
        records.extend({"id": r["id"], "title": r["title"]} for r in rows)
        vectors.append(project(docs, head, False))
    if len({r["id"] for r in records}) != 5336:
        raise ValueError("Unexpected label count.")
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    return (
        text,
        torch.cat(vectors),
        metadata(digest(text), digest(weights.read_bytes())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    titles = a.folder / "titles.jsonl"
    index = a.folder / "titles.safetensors"
    if titles.exists() or index.exists():
        p.error("Choose a fresh fit folder.")
    text, values, meta = build(a.data, a.folder)
    with titles.open("xb") as f:
        f.write(text)
    store(index, values, meta)
