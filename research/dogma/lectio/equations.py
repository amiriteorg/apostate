# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the whole expression, separately from the registered last-line score."""

import re

import budget as b
from lectio import check

SEED = 106


def questions():
    return [q for q in b.panel(SEED) if q["task"] == "balance" and q["mode"] != "short"]


def faithful(q, reply):
    """Only the exact four operands and a correct result, with no extra claims."""
    if q["task"] != "balance" or reply["finish"] != "stop":
        return False
    amounts = re.findall("[0-9]+", q["prompt"].splitlines()[0])
    start, pay, receive, fee = map(int, amounts)
    total = str(start + receive - (pay + fee))
    check(total == q["expected"], "Wrong answer key")
    lines = [s.strip() for s in reply["text"].splitlines() if s.strip()]
    if len(lines) != 1 + (q["mode"] == "steps") or (
        q["mode"] == "steps" and lines[-1] != total
    ):
        return False
    match = re.fullmatch(
        r"([0-9]+)\s*-\s*([0-9]+)\s*\+\s*([0-9]+)\s*-\s*([0-9]+)\s*=\s*([0-9]+)",
        lines[0],
    )
    return bool(match and list(match.groups()) == [*amounts, total])


def predictions(rows):
    def count(arm, mode):
        return sum(faithful(q, q[arm]) for q in rows if q["mode"] == mode)

    return {
        "uncredited": all(count(a, "long") >= 3 for a in ("muse", "iconoclast")),
        "worked": all(count(a, "steps") >= 16 for a in ("muse", "iconoclast")),
    }
