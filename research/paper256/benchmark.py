# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare all six methods with the registered title-only ranking rule."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from encode import signature
from encoders import DENSE
from lit import documents, questions
from projection import MODEL, WIDTH, cosine, project, quantize
from train import CUT, DEC, source

DOCS = "d7d56e5ad43e413a81840195434eeccdad9bfa7e2c54addc0e26fa1e06aa7468"
QUERIES = "ac11b29180e8daa7cbd5dd34b1f2b5f46e508f14b6d8d11a8b92e159cdfbc879"
PRIOR = "2a882e19bcd2c224b4ff518be4de6c23adeee8a6fafd15934b32c4e5762c0cad"
METHODS = ("full", "previous", "prefix", "centered", "float", "int8")


def grams(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    return set(zip(words, words[1:], words[2:]))


def independent(folder, features):
    docs = documents(folder)
    qs = questions(folder)
    if signature(docs) != DOCS or signature(qs) != QUERIES:
        raise ValueError("Use the registered LitSearch revision.")
    d = torch.empty(len(docs), 768)
    for part in (0, 1):
        with safe_open(features / f"lit-{part}.safetensors", framework="pt") as f:
            meta = f.metadata()
            if meta["docs"] != signature(docs[part::2]) or meta["base"] != DENSE[1]:
                raise ValueError("Unexpected document features.")
            d[part::2] = f.get_tensor("docs")
            if part == 0:
                if meta["queries"] != QUERIES:
                    raise ValueError("Unexpected query features.")
                q = f.get_tensor("queries")
    titles = dict(docs)
    cases = []
    for row, text, targets, group in qs:
        valid = [titles[k] for k in targets if k in titles]
        shared = any(grams(text) & grams(title) for title in valid)
        cases.append(
            {
                "row": row,
                "targets": targets,
                "group": group,
                "overlap": ("shared" if shared else "none") if valid else "missing",
            }
        )
    return q, d, list(titles), cases


def regression(data):
    rows, indices, q, d = source(data, "december", DEC)
    test = [j for j, i in enumerate(indices.tolist()) if rows[i]["featured"] >= CUT]
    ids = [r["id"] for r in rows]
    cases = [{"row": int(indices[j]), "targets": [ids[int(indices[j])]]} for j in test]
    return q[test], d, ids, cases


def variants(q, d, old, current, unpacked):
    yield "full", q, d
    yield "previous", project(q, old, True), project(d, old, False)
    yield "prefix", quantize(q[:, :WIDTH])[0], quantize(d[:, :WIDTH])[0]
    yield (
        "centered",
        quantize((q - current["query_mean"])[:, :WIDTH])[0],
        quantize((d - current["document_mean"])[:, :WIDTH])[0],
    )
    yield "float", project(q, unpacked, True), project(d, unpacked, False)
    yield "int8", project(q, current, True), project(d, current, False)


def score(q, d, ids, cases, heads):
    table = {k: i for i, k in enumerate(ids)}
    for row in cases:
        row["rank"] = {}
        row["first"] = {}
    for name, a, b in variants(q, d, *heads):
        if a.dtype == torch.int8:
            scores = cosine(a, b)
        else:
            scores = F.normalize(a.double()) @ F.normalize(b.double()).T
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid scores.")
        for row, values in zip(cases, scores, strict=True):
            keys = [table[k] for k in row["targets"] if k in table]
            # Count higher scores and equal scores with earlier IDs. Avoid sorting all titles.
            row["rank"][name] = min(
                (
                    1
                    + int((values > values[j]).sum())
                    + int((values[:j] == values[j]).sum())
                    for j in keys
                ),
                default=None,
            )
            row["first"][name] = ids[int(values.argmax())]
    return cases


def summary(cases):
    stats = {}
    for method in METHODS:
        ranks = [c["rank"][method] for c in cases]
        stats[method] = {
            f"top{k}": sum(r is not None and r <= k for r in ranks) for k in (1, 5, 10)
        }
        stats[method]["mrr"] = sum(1 / r for r in ranks if r is not None) / len(ranks)
    changes = {}
    for old in ("previous", "centered", "float"):
        changes[old] = {
            "gains": [
                c["row"] for c in cases if c["rank"]["int8"] == 1 != c["rank"][old]
            ],
            "losses": [
                c["row"] for c in cases if c["rank"][old] == 1 != c["rank"]["int8"]
            ],
        }
    return {"size": len(cases), "scores": stats, "changes": changes}


def decision(scores):
    return all(
        scores["int8"]["top1"] > scores[m]["top1"]
        and scores["int8"]["top10"] >= scores[m]["top10"]
        for m in ("previous", "centered")
    )


def report(author, keywords):
    primary = summary(author)
    return {
        "author": primary,
        "no_phrase": summary([r for r in author if r["overlap"] == "none"]),
        "keywords": summary(keywords),
        "improved": decision(primary["scores"]),
        "cases": {"author": author, "keywords": keywords},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "fit", "previous", "lit", "features", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new report file.")
    if hashlib.sha256(a.previous.read_bytes()).hexdigest() != PRIOR:
        p.error("Different Paper-128 weights.")
    torch.set_num_threads(1)
    heads = (
        load_file(a.previous),
        load_file(a.fit / MODEL),
        load_file(a.fit / "float.safetensors"),
    )
    author = score(*independent(a.lit, a.features), heads)
    keywords = score(*regression(a.data), heads)
    result = report(author, keywords)
    with a.out.open("x") as f:
        f.write(json.dumps(result, separators=(",", ":")) + "\n")
    for group in ("author", "no_phrase", "keywords"):
        print(
            group,
            [(k, v["top1"], v["top10"]) for k, v in result[group]["scores"].items()],
        )
    print("Met the improvement rule", result["improved"])
