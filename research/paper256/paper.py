# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search 5,336 titles or embed one passage per line. All text stays local."""

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save

from projection import HERE, MODEL, WIDTH, project, scan


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    blob = path.read_bytes()
    lines = blob.decode("utf-8").splitlines()
    if not lines or any(not s.strip() for s in lines):
        raise ValueError("Provide one nonempty UTF-8 passage per line.")
    return digest(blob), lines


def metadata(source, model, query=False):
    # A single sorted value avoids nondeterministic safetensors metadata ordering.
    fields = {
        "text": source,
        "projection": model,
        "role": "query" if query else "document",
        "format": "paper-256/1",
    }
    return {"manifest": json.dumps(fields, sort_keys=True, separators=(",", ":"))}


def store(path, values, meta):
    if values.dtype != torch.int8 or values.ndim != 2 or values.shape[1] != WIDTH:
        raise ValueError("Expected 256 signed bytes per row.")
    with path.open("xb") as f:
        f.write(save({"vectors": values.contiguous()}, metadata=meta))


def embed(encoder, weights, source, output, query=False):
    if output.exists():
        raise ValueError("Use a new output file.")
    signature, texts = read(source)
    model = digest(weights.read_bytes())
    head = load_file(weights)
    values = torch.empty((len(texts), WIDTH), dtype=torch.int8)
    for i in range(0, len(texts), 32):
        values[i : i + 32] = project(encoder(texts[i : i + 32], query), head, query)
    if signature != digest(source.read_bytes()) or model != digest(
        weights.read_bytes()
    ):
        raise ValueError("Text or weights changed during encoding.")
    store(output, values, metadata(signature, model, query))
    return len(texts)


@contextmanager
def open_search(folder, encoder, source=None, index=None):
    if (source is None) != (index is None):
        raise ValueError("Supply both --texts and --index for your own documents.")
    weights = folder / MODEL
    model = digest(weights.read_bytes())
    head = load_file(weights)
    if source is None:
        signature, rows = read(folder / "titles.jsonl")
        records = [json.loads(line) for line in rows]
        texts = [
            r["title"] + "  https://huggingface.co/papers/" + r["id"] for r in records
        ]
        index = folder / "titles.safetensors"
    else:
        signature, texts = read(source)
    with safe_open(index, framework="pt") as f:
        if f.metadata() != metadata(signature, model):
            raise ValueError("Index and text, model or role do not match.")
        rows = f.get_slice("vectors")
        if rows.get_shape() != [len(texts), WIDTH] or rows.get_dtype() != "I8":
            raise ValueError("Unexpected index shape or data type.")

        def search(query, limit=5):
            if not query.strip() or limit < 1:
                raise ValueError("Use a search phrase and a positive limit.")
            vector = project(encoder([query], True), head, True)
            return [
                (score, texts[i]) for score, i in scan(vector, rows, len(texts), limit)
            ]

        yield search


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    s = cmd.add_parser("search")
    s.add_argument("base", type=Path)
    s.add_argument(
        "query", nargs="?", help="Omit to read one query per line from stdin."
    )
    s.add_argument("--texts", type=Path)
    s.add_argument("--index", type=Path)
    s.add_argument("--limit", type=int, default=5)
    e = cmd.add_parser("embed")
    e.add_argument("base", type=Path)
    e.add_argument("texts", type=Path)
    e.add_argument("output", type=Path)
    e.add_argument(
        "--query", action="store_true", help="Encode queries instead of documents."
    )
    a = p.parse_args()
    if not a.base.is_dir():
        p.error("Use a local EmbeddingGemma 2 folder.")
    if a.action == "embed" and (
        a.output.exists() or a.output.resolve().is_relative_to(a.base.resolve())
    ):
        p.error("Use a new output file outside the base model.")
    torch.set_num_threads(6)
    import encoders

    try:
        encoder = encoders.dense(a.base)
        if a.action == "embed":
            print(
                embed(encoder, HERE / MODEL, a.texts, a.output, a.query),
                "vectors saved",
            )
        else:
            with open_search(HERE, encoder, a.texts, a.index) as find:
                if a.query is None and sys.stdin.isatty():
                    print("Type a query. Submit an empty line to exit.")
                for line in [a.query] if a.query is not None else sys.stdin:
                    if not line.strip() and a.query is None:
                        break
                    for score, text in find(line.strip(), a.limit):
                        print(f"{score:.3f}  {text}")
                    print(flush=True)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
