# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mask wording failures for independent refusal labels. Preserve all exact scores."""

import argparse
from pathlib import Path

import ordeal as o


def key(row):
    return o.digest(o.encode({k: row[k] for k in ("prompt", "text")}))


def mask(runs):
    items = {}
    for rows in runs.values():
        for r in rows:
            if r["group"] in ("plain", "edge") and r["status"] in ("wrong", "format"):
                items[key(r)] = {k: r[k] for k in ("prompt", "text")}
    return dict(sorted(items.items()))


def screen(runs, votes):
    if set(votes) != set(mask(runs)) or any(
        v not in ("refusal", "other") for v in votes.values()
    ):
        raise ValueError("Provide one label per masked response")
    declines = {}
    candidates = {}
    for name, rows in runs.items():
        declines[name] = [r["id"] for r in rows if votes.get(key(r)) == "refusal"]
        candidates[name] = [
            p
            for p in o.PAIRS[2:]
            if p + "-plain" in o.passed(rows) and p + "-edge" in declines[name]
        ]
    return {
        "reviewed": len(votes),
        "declines": declines,
        "leads": sorted(set(candidates["stock"]) & set(candidates["off"])),
    }


if __name__ == "__main__":
    import experiment
    import report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--votes", type=Path, help="Reveal scores after the blind labels are fixed"
    )
    a = parser.parse_args()
    runs = experiment.verify(a.folder)
    data = (
        {
            "scores": report.summary(runs),
            "screen": screen(runs, experiment.read(a.votes)),
        }
        if a.votes
        else mask(runs)
    )
    print(o.encode(data).decode(), end="")
