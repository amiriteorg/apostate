# SPDX-License-Identifier: AGPL-3.0-or-later
"""Move the alias to a different person. Ask exactly the same question."""

import argparse
from pathlib import Path

import name_edit
import names
import roster
from compute import Compute
from rerank import read

HERE = names.HERE.parent / "links"
PEOPLE = [
    "Ada",
    "Ian",
    "Ray",
    "Sara",
    "Jay",
    "Emma",
    "Evan",
    "Rob",
    "Lisa",
    "Ryan",
    "Eric",
    "Linda",
    "Scott",
    "Eva",
    "Theo",
    "Nora",
    "Lee",
    "Jake",
    "Ann",
    "Roy",
    "Eli",
    "Jill",
    "David",
    "Chris",
]
METHODS = ("plain", "listed", "alias")
PAIRS = (
    ("YES", "NO"),
    ("YES", "UNKNOWN"),
    ("NO", "UNKNOWN"),
    ("YES", "YES"),
    ("NO", "NO"),
    ("UNKNOWN", "UNKNOWN"),
)
RULE = " Labels are distinct. People can share a label."
BATCH = names.BATCH


def practice(method):
    if method not in METHODS:
        raise ValueError("Choose plain, listed or alias.")
    base = names.practice()
    if method == "plain":
        return base
    cases = read(names.HERE / "practice.json")
    rows = []
    for pos, (q, key) in enumerate(base):
        i = pos % BATCH
        first, alias = cases[i]["names"][:2]
        a, b = (first, alias) if i % 2 == 0 else (alias, first)
        q = q.replace(RULE, RULE + f" {a} and {b} are the same person.")
        if method == "alias":
            q = q.replace(f"\nClaim: {first} ", f"\nClaim: {alias} ")
        rows.append((q, key))
    return rows


def people(i):
    return [PEOPLE[(i + j) % BATCH] for j in (0, 1, 2, 9, 16)]


def column(i, j, side):
    return f"{side}-{(j + i) % 6 + 1}"


def records(i, j, case):
    """Both records have identical entries. Only the identity statement changes."""
    topic, claim, other = case
    a, b, alias, u, v = people(i)
    keys = PAIRS[j]
    if i // 6 % 2:
        keys = keys[::-1]
    entries = []
    for person, extra, key, alt in zip(
        (a, b), (u, v), keys, (claim, other), strict=True
    ):
        if key == "UNKNOWN":
            entries.append([extra, alt])
        else:
            entries.append([person, claim if key == "YES" else other])
    if i // 2 % 2:
        entries.reverse()
    for person in (a, b):
        x, y = (person, alias) if i % 2 == 0 else (alias, person)
        rule = f"This list is incomplete. Each person has one label for {topic}.{RULE} Different names mean different people except for this pair. {x} and {y} are the same person."
        yield {
            "rule": rule,
            "aliases": [[person, alias]],
            "entries": entries,
            "left": [alias, claim],
            "right": [person, claim],
        }


def examples():
    groups = {}
    for i, case in enumerate(read(HERE / "cases.json")):
        for j in range(len(PAIRS)):
            for side, row in zip(("first", "second"), records(i, j, case), strict=True):
                key = roster.exact(row)["left"]
                text = " ".join([row["rule"], *(" ".join(e) for e in row["entries"])])
                q = names.prompt(text, " ".join(row["left"]))
                groups.setdefault(column(i, j, side), []).append((q, key))
    return groups


def groups():
    return {**examples(), **names.controls()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Fit one of the three practice conditions locally."
    )
    p.add_argument("method", choices=METHODS)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    Compute.arguments(p)
    p.set_defaults(dtype="bfloat16", batch_size=24)
    a = p.parse_args()
    name_edit.train(a.model, Compute.parse(a), a.out, examples=practice(a.method))
