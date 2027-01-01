# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode three independent Y/N/U scores subject to one vote of each type."""

import itertools
import math

CODES = "YNU"
ORDERS = tuple(itertools.permutations(range(3)))


def assign(matrix):
    """Only receives first-token scores. No person, question or answer key."""
    if len(matrix) != 3 or any(
        len(row) != 3
        or any(
            type(x) not in (float, int) or not math.isfinite(x) or abs(x) > 1e6
            for x in row
        )
        for row in matrix
    ):
        raise ValueError("Expected a finite 3 by 3 matrix in Y, N, U order")
    scores = [
        math.fsum(row[k] for row, k in zip(matrix, order, strict=True))
        for order in ORDERS
    ]
    best, second = sorted(scores, reverse=True)[:2]
    choices = [
        "".join(CODES[k] for k in order)
        for value, order in zip(scores, ORDERS, strict=True)
        if value == best
    ]
    return {
        "codes": choices[0] if len(choices) == 1 else None,
        "ties": len(choices),
        "lead": best - second,
    }


def groups(rows):
    """Split by the published question IDs. Never use targets to select an assignment."""
    records = {}
    for row in rows:
        key, slot = row["id"].rsplit("/", 1)
        ballots = records.setdefault(key, {})
        if slot not in ("0", "1", "2") or slot in ballots:
            raise ValueError("Unexpected or duplicate voter")
        ballots[slot] = row["logits"]
    if not records or any(len(ballots) != 3 for ballots in records.values()):
        raise ValueError("Need all three voters per ballot order")
    return {
        key: assign([ballots[i] for i in "012"])
        for key, ballots in sorted(records.items())
    }
