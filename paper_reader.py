# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a static rank inspector without a model runtime."""

import hashlib
import json

from opposite_reader import render
from protocol import ROOT

HERE = ROOT / "research/paper"
METHODS = {
    "full": "Full 768",
    "prefix": "First 128",
    "centered": "Centered 128",
    "paper": "Paper-128",
    "sparse": "Sparse",
    "hybrid": "Paper + sparse",
}


def evidence():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Different paper artifact {name}.")
    rows = [
        json.loads(line) for line in (HERE / "papers.jsonl").read_bytes().splitlines()
    ]
    result = json.loads((HERE / "results.json").read_bytes())
    cases = result["cases"]
    titles = {r["id"]: r["title"] for r in rows}
    keys = {
        r["id"]: r["query"]
        for r in rows
        if r["query"] and r["featured"] >= "2026-12-23"
    }
    if (
        len(titles) != 992
        or len(cases) != 128
        or list(keys) != [r["id"] for r in cases]
    ):
        raise ValueError("Changed paper split.")
    for method in METHODS:
        for case in cases:
            rank = case["rank"][method]
            best = case["prediction"][method]
            if (
                best not in titles
                or (best == case["id"]) != (rank == 1)
                or not 1 <= rank <= 992
            ):
                raise ValueError("Inconsistent title or rank.")
        for n in (1, 5, 10):
            if (
                sum(c["rank"][method] <= n for c in cases)
                != result["metrics"][method][f"top{n}"]
            ):
                raise ValueError("Changed number of hits.")
    return {"titles": titles, "keys": keys, "cases": cases, "methods": METHODS}


def published():
    return render("paper.html.in", evidence())
