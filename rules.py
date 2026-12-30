# SPDX-License-Identifier: AGPL-3.0-or-later
"""Does one word change the verdict when it changes the rule?"""

import names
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


def prompt(topic, version, identity, facts, claim):
    text = f"This list is incomplete. {rule(topic, version)} Labels are distinct. People can share a label. Different names mean different people except for this pair. {identity} {facts}"
    return names.prompt(text, claim)


def example(i, case, state):
    topic, claim, other = case
    target, alias, extra, spare = people(i)
    a, b = (target, alias) if i % 2 == 0 else (alias, target)
    identity = f"{a} and {b} are the same person."
    who = spare if state == "missing" else target
    fact = claim if state == "match" else other
    rows = [f"{who} {fact}", f"{extra} {claim if i // 4 % 2 else other}"]
    if i // 2 % 2:
        rows.reverse()
    return {
        "topic": topic,
        "identity": identity,
        "facts": " ".join(rows),
        "listed": f"{target} {claim}",
        "alias": f"{alias} {claim}",
    }


def expected(version, state):
    if state == "match":
        return "YES"
    if state == "other" and version in ("one", "cannot"):
        return "NO"
    return "UNKNOWN"


def column(i, state, version, side):
    return f"{version}-{side}-{(STATES.index(state) - i) % 3 + 1}"


def groups():
    cols = {}
    for i, case in enumerate(read(HERE / "cases.json")):
        for state in STATES:
            e = example(i, case, state)
            for version in VERSIONS:
                for side in SIDES:
                    key = column(i, state, version, side)
                    question = prompt(
                        e["topic"], version, e["identity"], e["facts"], e[side]
                    )
                    cols.setdefault(key, []).append(
                        (question, expected(version, state))
                    )
    return cols
