# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute the saved head's test ranks and every projected title without a GPU or transformer."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(model, cache):
    for folder in (model, cache):
        for row in (folder / "SHA256SUMS").read_text().splitlines():
            checksum, name = row.split("  ", 1)
            check(
                Path(name).name == name
                and hashlib.sha256((folder / name).read_bytes()).hexdigest()
                == checksum,
                "Changed " + name,
            )
    check(
        (cache / "papers.jsonl").read_bytes() == (model / "papers.jsonl").read_bytes(),
        "Changed metadata",
    )
    rows = [
        json.loads(line) for line in (model / "papers.jsonl").read_bytes().splitlines()
    ]
    saved = json.loads((model / "results.json").read_bytes())
    inputs = load_file(cache / "dense.safetensors")
    sparse = load_file(cache / "sparse.safetensors")["scores"]
    head = load_file(model / "paper-128.safetensors")
    emb = load_file(model / "titles.safetensors")["vectors"]
    train = [
        i for i, r in enumerate(rows) if r["query"] and r["featured"] < "2026-12-23"
    ]
    test = [
        i for i, r in enumerate(rows) if r["query"] and r["featured"] >= "2026-12-23"
    ]
    check(
        len(rows) == 992
        and len(train) == 444
        and len(test) == 128
        and max(train) < min(test),
        "Wrong split",
    )
    check(
        len({r["id"] for r in rows}) == 992
        and len({r["query"] for r in rows if r["query"]}) == 572,
        "Duplicate pair",
    )
    check(
        len(saved["cases"]) == len(test)
        and inputs["queries"].shape == (572, 768)
        and sparse.shape == (572, 992),
        "Wrong queries",
    )
    q = inputs["queries"].double()
    d = inputs["docs"].double()

    def unit(v):
        return v / v.norm(dim=1, keepdim=True)

    def positions(v):
        return torch.argsort(torch.argsort(-v, stable=True), stable=True) + 1

    qa = q[:444].mean(0)
    da = d[train].mean(0)
    check(
        torch.allclose(qa, head["query_mean"].double(), atol=1e-6)
        and torch.allclose(da, head["document_mean"].double(), atol=1e-6),
        "Wrong centers",
    )
    w = head["projection"].double().T
    docs = unit((d - da) @ w)
    check(
        emb.shape == (992, 128) and torch.allclose(emb.double(), docs, atol=1e-6),
        "Wrong title vectors",
    )
    q = q[444:]
    rankings = {
        "paper": positions(unit((q - qa) @ w) @ docs.T),
        "prefix": positions(unit(q[:, :128]) @ unit(d[:, :128]).T),
        "centered": positions(unit((q - qa)[:, :128]) @ unit((d - da)[:, :128]).T),
        "full": positions(q @ d.T),
        "sparse": positions(sparse[444:]),
    }
    rankings["hybrid"] = positions(
        1.0 / (60 + rankings["paper"]) + 1.0 / (60 + rankings["sparse"])
    )
    for label, ranks in rankings.items():
        relevant = ranks[torch.arange(128), test]
        for i, case in enumerate(saved["cases"]):
            check(
                case["id"] == rows[test[i]]["id"]
                and case["rank"][label] == int(relevant[i])
                and case["prediction"][label] == rows[int(ranks[i].argmin())]["id"],
                f"Changed result for {label} on {case['id']}.",
            )
        metrics = saved["metrics"][label]
        for k in (1, 5, 10):
            check(
                int((relevant <= k).sum()) == metrics["top" + str(k)], "Changed recall"
            )
        check(
            abs(float((1.0 / relevant.double()).mean()) - metrics["mrr"]) < 1e-12,
            "Changed reciprocal rank",
        )
        baseline = rankings["prefix"][torch.arange(128), test] == 1
        check(
            metrics["gains_vs_prefix"] == int(((relevant == 1) & ~baseline).sum())
            and metrics["losses_vs_prefix"] == int(((relevant > 1) & baseline).sum()),
            "Changed paired result",
        )
    print(
        "Verified 992 projected documents and all 128 held-out ranks, predictions and paired changes for six methods."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    verify(a.model, a.cache)
