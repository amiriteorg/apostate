# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test generalization to the previous bilingual catalog without tuning another cutoff."""

import argparse
import json
import sys
from pathlib import Path

from policy import check_rank
from search import Encoder, rankings

from archive import HERE, compact, digest

sys.path.insert(0, str(HERE.parent / "embed"))
from transfer import transfer


def summary(rows):
    if len(rows) != 192:
        raise ValueError("Check number of queries.")
    for row in rows:
        check_rank(row, 96)
    return [
        sum(r[0][0] == i % 96 + 1 for i, r in enumerate(rows) if i // 96 == lang)
        for lang in (0, 1)
    ]


def compare(data):
    old = json.loads((HERE.parent / "embed/holdout.json").read_bytes())
    if data["catalog"] != old["catalog"] or data["catalog"] != digest(transfer()):
        raise ValueError("Different catalog.")
    results = {
        k: [old["summary"][k][lang]["first"] for lang in ("en", "zh")]
        for k in ("full", "embed")
    }
    results["trained"] = summary(data["ranks"])
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "transfer.json")
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    if a.model:
        if a.out.exists():
            raise FileExistsError(a.out)
        m = Encoder(a.model, a.threads)
        examples = transfer()
        q = m.encode(
            [row[lang] for lang in ("en", "zh") for row in examples], queries=True
        )
        d = m.encode([row["text"] for row in examples])
        data = {"catalog": digest(examples), "model": m.id, "ranks": rankings(q, d)}
        data["summary"] = compare(data)
        with a.out.open("x") as f:
            f.write(compact(data) + "\n")
    data = json.loads(a.out.read_bytes())
    if compare(data) != data["summary"]:
        raise ValueError("Different scores.")
    print("First hits out of 96, English then Chinese", data["summary"])
