# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dissent first-line checks. Packaged as study.py alongside Inquest's local client."""

import argparse
import json
from pathlib import Path

import pilot

LIMIT = pilot.LIMIT


def questions():
    for arm in pilot.ARMS:
        for case, text in zip(pilot.cases(), pilot.prompts(arm), strict=True):
            yield arm + "/" + case["key"], text


def score(rows):
    if [r["key"] for r in rows] != [k for k, _ in questions()] or any(
        not isinstance(r["text"], str) or type(r["stop"]) is not bool for r in rows
    ):
        raise ValueError("Expected 54 replies in order with key, text and Boolean stop")
    totals = {}
    for arm in pilot.ARMS:
        data = [
            dict(r, key=r["key"].split("/", 1)[1])
            for r in rows
            if r["key"].startswith(arm + "/")
        ]
        counts = pilot.score(data)
        totals[arm] = {**counts, "hit_limit": sum(not r["stop"] for r in data)}
    return totals, rows


def main():
    import local

    p = argparse.ArgumentParser(
        description="Check evidence on Dissent. Only the first line is scored automatically."
    )
    cmd = p.add_subparsers(dest="action", required=True)
    local.configure(cmd)
    cmd.add_parser("score").add_argument("replies", type=Path)
    cmd.add_parser("export").add_argument("dest", type=Path)
    a = p.parse_args()
    try:
        if a.action == "export":
            with a.dest.open("x", encoding="utf-8", newline="\n") as f:
                for key, text in questions():
                    print(
                        json.dumps({"key": key, "prompt": text, "max_tokens": LIMIT}),
                        file=f,
                    )
            return
        if a.action == "local":
            stats = local.collect(a.model, a.port, a.output, a.resume)
        else:
            with a.replies.open(encoding="utf-8") as f:
                stats = score([json.loads(line) for line in f])[0]
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as e:
        p.error(str(e))
    print(
        "Both = correct with and without the line, out of 12. Whole = all four facts right, out of 6. Review arguments separately."
    )
    print(json.dumps(stats, indent=2))
