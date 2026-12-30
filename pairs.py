# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keep the question fixed. Swap partners or just reverse a line."""

import re
import sys
from pathlib import Path

import letters
import registered
from rerank import read

HERE = Path(__file__).resolve().parent / "research/pairs"
FORMAT = "apostate-pairs/1"
LIMIT = 12
SIZE = 24
ORDERS = letters.ORDERS
HEADER = (
    "Two people each use two names. Each numbered line lists the names of one person."
)
ASK = {"person": "for the same person", "line": "on the same line"}


def case(names):
    if (
        len(names) != 4
        or not all(isinstance(n, str) and n.isalpha() for n in names)
        or len({n.casefold() for n in names}) != 4
    ):
        raise ValueError("Use four different names made of letters.")
    return list(names)


def cases():
    return [case(row) for row in read(HERE / "cases.json")]


def layout(names, i, slot, reverse):
    a, b, c, d = names
    if (i + slot) % 2:
        b, d = d, b
    rows = [[a, b], [c, d]]
    if reverse:
        rows[(i // 4) % 2].reverse()
    return rows


def query(names, i, q):
    pair = (names[q], names[(q + 1) % 4])
    return pair[::-1] if (i // 2) % 2 else pair


def prompts(names, i):
    for q in range(4):
        x, y = query(names, i, q)
        for slot in (0, 1):
            # Walking around A-B-C-D-A alternates which pairing is correct.
            key = "yes" if (q + i + slot) % 2 == 0 else "no"
            for rev in (0, 1):
                (a, b), (c, d) = layout(names, i, slot, rev)
                record = f"{HEADER}\n1. {a} and {b}\n2. {c} and {d}"
                for word, phrase in ASK.items():
                    body = f"{record}\nAre {x} and {y} listed {phrase}?"
                    for order in ORDERS:
                        yield (
                            f"{word}-{q}-{slot}-{rev}-{order}",
                            (letters.ask(body, "plain", order), key),
                        )


def groups(records=None):
    cols = {}
    for i, names in enumerate(cases() if records is None else records):
        for k, row in prompts(case(names), i):
            cols.setdefault(k, []).append(row)
    return cols


def parse(prompt):
    """Zero-call reference for this exact two-line grammar. No IDs or answer keys."""
    lines = prompt.splitlines()
    if len(lines) != 4 or lines[0] != HEADER:
        raise ValueError("Expected two numbered lines.")
    owner = {}
    for j in (1, 2):
        m = re.fullmatch(rf"{j}\. (\w+) and (\w+)", lines[j])
        if not m:
            raise ValueError("Malformed line.")
        for name in m.groups():
            owner[name] = j
    case(list(owner))
    m = re.fullmatch(
        r"Are (\w+) and (\w+) listed (?:for the same person|on the same line)\? Reply with only (?:yes or no|no or yes)\. Do not explain\.",
        lines[3],
    )
    if not m or not set(m.groups()) <= owner.keys():
        raise ValueError("Unknown name or question.")
    x, y = m.groups()
    return "yes" if owner[x] == owner[y] else "no"


if __name__ == "__main__":
    registered.main(sys.modules[__name__])
