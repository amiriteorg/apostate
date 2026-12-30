# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask about the same owner four ways. Change one word or reverse the choices."""

import rows
from rerank import read

HERE = rows.HERE.parent / "reversal"
FORMAT = "apostate-reversal/1"
LIMIT = rows.LIMIT
SIZE = rows.SIZE
STATES = rows.STATES
SIDES = rows.SIDES
column = rows.column
PEOPLE = (
    "Vera",
    "Miles",
    "Ron",
    "Zoe",
    "Sean",
    "Morgan",
    "Vince",
    "Rosa",
    "Kent",
    "Ava",
    "Hugo",
    "Brenda",
    "Jonas",
    "Pete",
    "Cody",
    "Angela",
    "Hank",
    "Hazel",
    "Oliver",
    "Paula",
    "Todd",
    "Audrey",
    "Eve",
    "Marcus",
)
ORDERS = {"yn": "YES or NO", "ny": "NO or YES"}
WORDS = ("this", "another")
PROBES = {
    f"{word}{j}{order}": (word, j, order)
    for order in ORDERS
    for j in (1, 2)
    for word in WORDS
}


def record(i, topic, state, people=PEOPLE):
    named, alias, other, replacement = (people[(i + j) % SIZE] for j in (0, 1, 7, 13))
    owners = [named if state == "present" else replacement, other]
    if i // 2 % 2:
        owners.reverse()
    return {
        "topic": topic,
        "people": [named, alias],
        "owners": owners,
        "reverse": i >= 12,
    }


def prompts(row, side):
    people = row["people"]
    x, y = people[::-1] if row["reverse"] else people
    a, b = row["owners"]
    name = people[SIDES.index(side)]
    context = (
        f"List for the {row['topic']}. The list is incomplete. "
        f"{x} and {y} are the same person. All other names refer to different people. "
        "Only the numbered rows are entries.\n"
        f"1. {a}\n2. {b}\nPerson: {name}\n"
    )
    return {
        p: context
        + f"Does row {j} belong to {word} person? Reply with only {ORDERS[order]}. Do not explain."
        for p, (word, j, order) in PROBES.items()
    }


def answers(row):
    return {
        p: "YES"
        if (row["owners"][j - 1] in row["people"]) == (word == "this")
        else "NO"
        for p, (word, j, _) in PROBES.items()
    }


def groups(cases=None, *, people=PEOPLE):
    cols = {}
    for i, topic in enumerate(read(HERE / "cases.json") if cases is None else cases):
        for state in STATES:
            row = record(i, topic, state, people)
            keys = answers(row)
            for side in SIDES:
                for p, q in prompts(row, side).items():
                    cols.setdefault(column(i, state, side, p), []).append((q, keys[p]))
    return cols
