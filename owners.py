# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check each candidate separately before reading either claim."""

import brief_rows
import rows
from rerank import read

HERE = rows.HERE.parent / "owners"
FORMAT = "apostate-owners/1"
LIMIT = rows.LIMIT
SIZE = rows.SIZE
SIDES = rows.SIDES
STATES = rows.STATES
PROBES = ("check1", "check2", "index", "direct1", "direct2")
PEOPLE = (
    "Nina",
    "Clara",
    "Joseph",
    "Lily",
    "Dennis",
    "Pat",
    "Rebecca",
    "Jacob",
    "Shawn",
    "Veronica",
    "Penny",
    "Kenneth",
    "Craig",
    "Monica",
    "Erin",
    "Larry",
    "Wade",
    "Trevor",
    "Michelle",
    "Thomas",
    "Blake",
    "Joan",
    "Jason",
    "Ellie",
)
CHECK = (
    "Does row {} belong to this person, under either name? Reply with only YES or NO."
)
column = rows.column


def record(i, case, state):
    return rows.record(i, case, state, people=PEOPLE)


def prompts(row, side):
    base = rows.prompts(row, side)
    names = base["index"].removesuffix(rows.FIND)
    return {
        "check1": names + CHECK.format(1) + brief_rows.SUFFIX,
        "check2": names + CHECK.format(2) + brief_rows.SUFFIX,
        "index": base["index"] + brief_rows.SUFFIX,
        "direct1": base["direct1"],
        "direct2": base["direct2"],
    }


def answers(row):
    source = rows.answers(row)
    return {
        **{f"check{i}": "YES" if source["index"] == str(i) else "NO" for i in (1, 2)},
        **{k: source[k] for k in ("index", "direct1", "direct2")},
    }


def select(first, second):
    """Keep double matches separate from absence and from malformed replies."""
    return {
        ("YES", "NO"): "1",
        ("NO", "YES"): "2",
        ("NO", "NO"): "NONE",
        ("YES", "YES"): "CONFLICT",
    }.get((first, second))


def groups(cases=None):
    cols = {}
    for i, case in enumerate(read(HERE / "cases.json") if cases is None else cases):
        for state in STATES:
            row = record(i, case, state)
            keys = answers(row)
            for side in SIDES:
                qs = prompts(row, side)
                for p in PROBES:
                    cols.setdefault(column(i, state, side, p), []).append(
                        (qs[p], keys[p])
                    )
    return cols


def records():
    for i, case in enumerate(read(HERE / "cases.json")):
        for state in STATES:
            yield from rows.structured(record(i, case, state))


if __name__ == "__main__":
    import json

    for item in records():
        print(json.dumps(item, ensure_ascii=False))
