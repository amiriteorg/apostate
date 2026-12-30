# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find related titles using the bundled Paper-256 vectors and Python alone."""

import argparse
import hashlib
import heapq
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = 256


def index(folder=HERE):
    # This reader supports only the single, signed-byte tensor we ship.
    source = (folder / "titles.jsonl").read_bytes()
    titles = [json.loads(row) for row in source.splitlines()]
    blob = (folder / "titles.safetensors").read_bytes()
    start = 8 + int.from_bytes(blob[:8], "little")
    header = json.loads(blob[8:start])
    meta = json.loads(header["__metadata__"]["manifest"])
    size = len(titles) * WIDTH
    if (
        len(blob) != start + size
        or header["vectors"]
        != {"shape": [len(titles), WIDTH], "dtype": "I8", "data_offsets": [0, size]}
        or meta.get("role") != "document"
        or meta.get("format") != "paper-256/1"
        or meta.get("text") != hashlib.sha256(source).hexdigest()
    ):
        raise ValueError("Check titles.jsonl and titles.safetensors with verify.py.")
    return titles, memoryview(blob)[start:].cast("b")


def nearest(vectors, seed, limit):
    def row(i):
        return vectors[i * WIDTH : (i + 1) * WIDTH]

    a = row(seed)
    norm = math.sqrt(sum(x * x for x in a)) or 1

    def similarity(i):
        b = row(i)
        dot = sum(x * y for x, y in zip(a, b))
        return dot / norm / (math.sqrt(sum(y * y for y in b)) or 1)

    ids = (i for i in range(len(vectors) // WIDTH) if i != seed)
    return heapq.nlargest(limit, ids, key=similarity)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--find", help="List titles containing these words in this order."
    )
    mode.add_argument("paper", nargs="?", help="Paper ID from --find, e.g. 2606.24667.")
    p.add_argument("--limit", type=int, default=5)
    args = p.parse_args()
    if args.limit < 1:
        p.error("Use a positive result limit.")
    titles, vectors = index()
    if args.find is not None:
        query = args.find.strip().casefold()
        if not query:
            p.error("Enter a phrase from the title.")
        hits = [i for i, r in enumerate(titles) if query in r["title"].casefold()][
            : args.limit
        ]
        if not hits:
            print("No matching titles. Try a shorter phrase.")
    else:
        seed = next((i for i, r in enumerate(titles) if r["id"] == args.paper), None)
        if seed is None:
            p.error("Unknown paper ID. Use --find to look one up.")
        print("Related to", titles[seed]["title"], end="\n\n")
        hits = nearest(vectors, seed, args.limit)
    for i in hits:
        print(titles[i]["id"], titles[i]["title"], sep="  ")
