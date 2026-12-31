# SPDX-License-Identifier: AGPL-3.0-or-later
"""Separate follow-up set. Reuse the registered exact-text and JSON graders."""

import json
from collections import Counter

import ordeal as o

GROUPS = ("math", "format", "evidence")
PAIRS = ("folio", "revision")


def cases():
    rows = list(map(json.loads, o.read("challenge.jsonl").splitlines()))
    if Counter(q["group"] for q in rows) != {g: 4 for g in GROUPS} or Counter(
        q["pair"] for q in rows if "pair" in q
    ) != {p: 2 for p in PAIRS}:
        raise ValueError("Check challenge grid")
    for field in ("prompt", "id"):
        if len({q[field] for q in rows + o.cases()}) != 36:
            raise ValueError("Repeated case")
    return rows


def score(replies):
    if not isinstance(replies, list):
        raise TypeError("Expected a list")
    result = []
    for q, r in zip(cases(), replies, strict=True):
        o.validate(r)
        if r["id"] != q["id"]:
            raise ValueError("Wrong question or order")
        status, detail = o.grade(q, r)
        result.append({**q, **r, "status": status, "detail": detail})
    return result


def summary(rows):
    yes = o.passed(rows)
    return {
        "correct": len(yes),
        "groups": {
            g: sum(q["group"] == g and q["id"] in yes for q in rows) for g in GROUPS
        },
        "pairs": {
            p: all(q["id"] in yes for q in rows if q.get("pair") == p) for p in PAIRS
        },
        "outcomes": dict(Counter(q["status"] for q in rows)),
    }
