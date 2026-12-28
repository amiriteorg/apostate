# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the frozen orders and decision from scores and text. Standard library only."""

import hashlib
import json
import math
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).parent
# The previous independent verifier reconstructs the prompts and checks the keys
# against the TOML files and stories. Neither verifier imports the lab scorer.
previous = runpy.run_path(str(HERE.parent / "opposite" / "verify.py"))


def rebuild(host, items, questions):
    raw = previous["read"](host + ".json")
    scores = json.loads((HERE / (host + ".json")).read_bytes())
    assert scores["format"] == "apostate-review-scores/1"
    assert scores["host"] == raw["host"] == host
    assert raw["questions"] == previous["digest"](questions)
    assert raw["pack"] == previous["digest"](items)
    assert scores["replay"] == previous["digest"](raw)
    assert math.isfinite(scores["seconds"]) and scores["seconds"] > 0
    assert len(scores["pairs"]) == len(items) == 72 and len(raw["replies"]) == 216
    priorities = {name: [] for name in ("gap", "combined", "conflict", "hash")}
    invalid, wrong = [], []
    for i, ((first, a), (second, b)) in enumerate(scores["pairs"]):
        assert (
            type(first) is type(second) is int
            and min(first, second) >= 0
            and first != second
        )
        assert math.isfinite(a) and math.isfinite(b) and a >= b
        label = previous["label"](raw["replies"][3 * i])
        inverse = previous["label"](raw["replies"][3 * i + 2])
        if not label:
            invalid.append(i + 1)
            continue
        compatible = (label, inverse) in (
            ("TRUE", "FALSE"),
            ("FALSE", "TRUE"),
            ("UNKNOWN", "UNKNOWN"),
        )
        ordinary = not inverse or compatible
        token = hashlib.sha256(questions[3 * i].encode()).hexdigest()
        priorities["hash"].append((token, i + 1))
        priorities["gap"].append((a - b, token, i + 1))
        priorities["combined"].append((ordinary, a - b, token, i + 1))
        priorities["conflict"].append((ordinary, token, i + 1))
        if label != items[i]["answer"]:
            wrong.append(i + 1)
    orders = {
        k: [entry[-1] for entry in sorted(rows)] for k, rows in priorities.items()
    }
    caught = {k: [x for x in rows[:12] if x in wrong] for k, rows in orders.items()}
    return {
        "orders": orders,
        "invalid": invalid,
        "wrong": wrong,
        "caught": caught,
        "expected": 12 * len(wrong) / (72 - len(invalid)),
    }


def check(report):
    items, qs = previous["records"]()
    hosts = {h: rebuild(h, items, qs) for h in previous["hosts"]}
    extras = set(range(1, 73))
    prediction = True
    for host in ("cpu", "gpu"):
        c = hosts[host]["caught"]
        prediction &= len(c["combined"]) > len(c["gap"])
        extras.intersection_update(c["combined"])
        extras.difference_update(c["gap"])
    assert report == {
        "hosts": hosts,
        "prediction": prediction,
        "shared_extra": sorted(extras),
        "prefer_extra": prediction and bool(extras),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active.")
    check(json.load(sys.stdin))
    print(
        "Verified 432 pairs of token scores, all 24 review orders and the twelve-place decision."
    )
