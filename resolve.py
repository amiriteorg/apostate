# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask for the name and the fact separately, with the original record in every chat."""

import names
import partial_or
import roster
from rerank import read

HERE = names.HERE.parent / "resolve"
PEOPLE = (
    "Tom",
    "Anna",
    "Joy",
    "Peter",
    "Mark",
    "James",
    "Henry",
    "Dean",
    "Adam",
    "George",
    "Louis",
    "Laura",
    "Harry",
    "Luke",
    "Beth",
    "Ted",
    "Jim",
    "Anne",
    "Ali",
    "Ruby",
    "Hope",
    "Bill",
    "Maria",
    "Frank",
)
KINDS = ("change", "same")
SIDES = ("left", "right")
PROBES = ("direct", "who", "a", "b")
FORMAT = "apostate-resolve/1"
SIZE = 24
LIMIT = 12


def people(i):
    return [PEOPLE[(i + j) % SIZE] for j in (0, 1, 2, 9, 16)]


def record(i, kind, side, case):
    topic, claim, other = case
    a, b, alias, u, v = people(i)
    labels = partial_or.WORDS
    keys = (
        [labels[i % 3], labels[(i + 1) % 3]]
        if kind == "change"
        else [labels[(i // 3 + i) % 3]] * 2
    )
    if i // 3 % 2:
        keys.reverse()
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
    target = a if side == "left" else b
    x, y = (target, alias) if i % 2 == 0 else (alias, target)
    rule = f"This list is incomplete. Each person has one label for {topic}. Labels are distinct. People can share a label. Different names mean different people except for this pair. {x} and {y} are the same person."
    return {
        "rule": rule,
        "aliases": [[target, alias]],
        "entries": entries,
        "left": [a, claim],
        "right": [b, claim],
    }


def identity_prompt(text, alias, x, y):
    return f"Record: {text}\nWho is the same person as {alias}? Reply with only {x} or {y}. Do not explain."


def probes(row, reverse=False):
    """Use literal labels only to build the key. Both candidate prompts are asked."""
    keys = roster.exact(row)
    a, claim = row["left"]
    b, second = row["right"]
    target, alias = row["aliases"][0]
    if claim != second or target not in (a, b) or alias in (a, b) or a == b:
        raise ValueError(
            "Both candidates need the same claim and one must have the alias."
        )
    text = partial_or.roster({k: v for k, v in row.items() if k != "aliases"})["record"]
    x, y = (b, a) if reverse else (a, b)
    question = identity_prompt(text, alias, x, y)
    return {
        "direct": (
            names.prompt(text, f"{alias} {claim}"),
            keys["left" if target == a else "right"],
        ),
        "who": (question, target),
        "a": (names.prompt(text, f"{a} {claim}"), keys["left"]),
        "b": (names.prompt(text, f"{b} {claim}"), keys["right"]),
    }


def examples():
    cases = read(HERE / "cases.json")
    return {
        (i, kind, side): record(i, kind, side, c)
        for i, c in enumerate(cases)
        for kind in KINDS
        for side in SIDES
    }


def groups():
    cols = {}
    for (i, kind, side), row in examples().items():
        for probe, item in probes(row, i // 4 % 2).items():
            cols.setdefault(f"{kind}-{side}-{probe}", []).append(item)
    return cols
