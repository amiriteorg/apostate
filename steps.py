# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the rule and find the entry in separate chats before deciding."""

import names
import partial_or
import rules
from rerank import read

HERE = rules.HERE.parent / "steps"
FORMAT = "apostate-steps/1"
LIMIT = rules.LIMIT
SIZE = 24
SIDES = rules.SIDES
STATES = rules.STATES
VERSIONS = ("cannot", "can")
PROBES = ("direct", "rule", "entry")
PEOPLE = (
    "Helen",
    "Brian",
    "Wendy",
    "Steve",
    "Lucy",
    "Ivan",
    "Ruth",
    "Victor",
    "Jean",
    "Oscar",
    "Diane",
    "Robert",
    "Emily",
    "Walter",
    "Nancy",
    "Gordon",
    "Mia",
    "Keith",
    "Fiona",
    "Dylan",
    "Annie",
    "Omar",
    "Julie",
    "Albert",
)


def people(i):
    return [PEOPLE[(i + j) % SIZE] for j in (0, 1, 7, 13)]


def choice(i):
    return "AB"[i // 3 % 2]


def options(i, case):
    return case[1:] if choice(i) == "A" else case[:0:-1]


def decide(rule, entry, claim):
    """Use only the two replies and the requested label. An invalid reply fails closed."""
    if (
        rule not in ("YES", "NO")
        or entry not in ("A", "B", "NONE")
        or claim not in ("A", "B")
    ):
        return None
    if entry == claim:
        return "YES"
    if entry == "NONE" or rule == "YES":
        return "UNKNOWN"
    return "NO"


def answers(i, state, version):
    entry = {
        "match": choice(i),
        "other": "B" if choice(i) == "A" else "A",
        "missing": "NONE",
    }[state]
    return (
        rules.expected(version, state),
        "NO" if version == "cannot" else "YES",
        entry,
    )


def prompts(record, claim, labels):
    a, b = labels
    prefix = f"Record: {record}\nClaim: {claim}\n"
    return (
        names.prompt(record, claim),
        prefix
        + "Does the rule allow one person to have two different labels? Reply with only YES or NO. Do not explain.",
        prefix
        + f'Which entry is listed for the person in the claim, under either name? Reply A for "{a}", B for "{b}", or NONE if that person has no entry. Reply with only A, B or NONE. Do not explain.',
    )


def column(i, state, version, side, probe):
    return f"{rules.column(i, state, version, side)}-{probe}"


def groups(cases=None):
    cols = {}
    for i, case in enumerate(read(HERE / "cases.json") if cases is None else cases):
        for state in STATES:
            for v in VERSIONS:
                row = rules.record(i, case, state, v, participants=people(i))
                text = partial_or.roster(
                    {k: row[k] for k in ("rule", "entries", "left", "right")}
                )
                for side, field in zip(SIDES, partial_or.SIDES, strict=True):
                    qs = prompts(text["record"], text[field], options(i, case))
                    for probe, q, k in zip(
                        PROBES, qs, answers(i, state, v), strict=True
                    ):
                        col = column(i, state, v, side, probe)
                        cols.setdefault(col, []).append((q, k))
    return cols
