# SPDX-License-Identifier: AGPL-3.0-or-later
"""Does one word change the verdict when it changes the rule?"""

import names
import partial_or
import resolve
from rerank import read

HERE = resolve.HERE.parent / "rules"
FORMAT = "apostate-rules/1"
LIMIT = resolve.LIMIT
SIZE = 24
SIDES = ("listed", "alias")
VERSIONS = ("one", "more", "cannot", "can")
STATES = ("match", "other", "missing")
PEOPLE = (
    "Kelly",
    "Simon",
    "Sarah",
    "Martin",
    "Rachel",
    "Carl",
    "Neil",
    "Taylor",
    "Josh",
    "Andy",
    "Susan",
    "Bruce",
    "Matt",
    "Gary",
    "Jamie",
    "Carol",
    "Alan",
    "Tony",
    "Jordan",
    "Charlie",
    "Kevin",
    "Jess",
    "Dave",
    "Robin",
)


def people(i):
    return [PEOPLE[(i + j) % SIZE] for j in (0, 1, 7, 13)]


def rule(topic, version):
    if version == "one":
        return f"Each person has one label for {topic}."
    if version == "more":
        return f"Each person has one or more labels for {topic}."
    if version in ("cannot", "can"):
        return f"Each person has at least one label for {topic}. A person {version} have two different labels."
    raise ValueError("Unknown rule.")


def record(i, case, state, version, *, participants=None):
    """The same evidence in a structured form for a model-free comparison."""
    topic, claim, other = case
    target, alias, extra, spare = people(i) if participants is None else participants
    a, b = (target, alias) if i % 2 == 0 else (alias, target)
    identity = f"{a} and {b} are the same person."
    who = spare if state == "missing" else target
    fact = claim if state == "match" else other
    entries = [[who, fact], [extra, claim if i // 4 % 2 else other]]
    if i // 2 % 2:
        entries.reverse()
    return {
        "rule": f"This list is incomplete. {rule(topic, version)} Labels are distinct. People can share a label. Different names mean different people except for this pair. {identity}",
        "exclusive": version in ("one", "cannot"),
        "aliases": [[target, alias]],
        "entries": entries,
        "left": [target, claim],
        "right": [alias, claim],
    }


def records(cases=None):
    if cases is None:
        cases = read(HERE / "cases.json")
    for i, case in enumerate(cases):
        for state in STATES:
            for v in VERSIONS:
                yield i, state, v, record(i, case, state, v)


def expected(version, state):
    if state == "match":
        return "YES"
    if state == "other" and version in ("one", "cannot"):
        return "NO"
    return "UNKNOWN"


def column(i, state, version, side):
    return f"{version}-{side}-{(STATES.index(state) - i) % 3 + 1}"


def groups(cases=None):
    cols = {}
    for i, state, v, row in records(cases):
        text = partial_or.roster(
            {k: row[k] for k in ("rule", "entries", "left", "right")}
        )
        for side, field in zip(SIDES, partial_or.SIDES, strict=True):
            col = column(i, state, v, side)
            question = names.prompt(text["record"], text[field])
            cols.setdefault(col, []).append((question, expected(v, state)))
    return cols


if __name__ == "__main__":
    import json

    for _, _, _, row in records():
        print(json.dumps(row, ensure_ascii=False))
