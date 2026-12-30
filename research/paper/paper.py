# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search the saved papers or embed and search a UTF-8 file locally."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save

import encoders
from fit import DATA, WIDTH, project

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    entries = path.read_text(encoding="utf-8").splitlines()
    if not entries or any(not x.strip() for x in entries):
        raise ValueError("Provide one nonempty passage per line.")
    return entries


def vectors(encode, head, entries, query=False):
    for i in range(0, len(entries), 16):
        yield project(encode(entries[i : i + 16], query), head, query)


def embed(encode, weights, source, out, query=False):
    if out.exists():
        raise ValueError("Choose a new output file.")
    signature = digest(source)
    model = digest(weights)
    entries = lines(source)
    data = torch.cat(list(vectors(encode, load_file(weights), entries, query)))
    if signature != digest(source) or model != digest(weights):
        raise ValueError("Input changed during encoding.")
    meta = {
        "source": signature,
        "model": model,
        "role": "query" if query else "document",
        "base": encoders.DENSE[1],
    }
    with out.open("xb") as f:
        f.write(save({"vectors": data}, metadata=meta))
    return list(data.shape)


def search(encode, folder, query, limit, source=None, index=None):
    weights = folder / "paper-128.safetensors"
    if not query.strip() or limit < 1:
        raise ValueError("Give a search phrase and a positive result count.")
    if source is None and index is None:
        source = folder / "papers.jsonl"
        if digest(source) != DATA:
            raise ValueError("Changed paper list.")
        entries = []
        for line in lines(source):
            r = json.loads(line)
            entries.append(r["title"] + "  https://huggingface.co/papers/" + r["id"])
        data = load_file(folder / "titles.safetensors")["vectors"]
    elif source and index:
        with safe_open(index, framework="pt") as f:
            if f.metadata() != {
                "source": digest(source),
                "model": digest(weights),
                "role": "document",
                "base": encoders.DENSE[1],
            }:
                raise ValueError(
                    "This index belongs to a different file, model or role."
                )
            data = f.get_tensor("vectors")
        entries = lines(source)
    else:
        raise ValueError("Supply both --texts and --index for your own documents.")
    if data.shape != (len(entries), WIDTH) or not torch.isfinite(data).all():
        raise ValueError("Unexpected vectors.")
    q = next(vectors(encode, load_file(weights), [query], True))[0]
    scores = data @ q
    return [
        (float(scores[i]), entries[i])
        for i in scores.argsort(descending=True, stable=True)[:limit].tolist()
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--folder",
        type=Path,
        default=HERE,
        help="Directory containing the projection and paper index.",
    )
    cmd = p.add_subparsers(dest="action", required=True)
    s = cmd.add_parser("search")
    s.add_argument("base", type=Path)
    s.add_argument("query")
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
    torch.set_num_threads(6)
    try:
        if not a.base.is_dir():
            raise ValueError("Use a local EmbeddingGemma 2 directory.")
        if a.action == "embed" and (
            a.output.exists() or a.output.resolve().is_relative_to(a.base.resolve())
        ):
            raise ValueError("Use a new output outside the base model.")
        encode = encoders.dense(a.base)
        if a.action == "embed":
            print(
                embed(
                    encode,
                    a.folder / "paper-128.safetensors",
                    a.texts,
                    a.output,
                    a.query,
                )
            )
        else:
            for score, text in search(
                encode, a.folder, a.query, a.limit, a.texts, a.index
            ):
                print(f"{score:.3f}  {text}")
    except (OSError, ValueError) as exc:
        p.error(str(exc))
