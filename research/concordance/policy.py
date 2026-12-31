# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make a local decision from the top three matches. Lines are numbered from one."""

import math
import re
import unicodedata


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def check_rank(rank, n):
    if (
        len(rank) != 3
        or any(
            len(m) != 2
            or type(m[0]) is not int
            or not 1 <= m[0] <= n
            or not number(m[1])
            or abs(m[1]) > 1.00001
            for m in rank
        )
        or len({m[0] for m in rank}) != 3
        or rank != sorted(rank, key=lambda m: (-m[1], m[0]))
    ):
        raise ValueError("Expected three distinct matches in order.")


def check_labels(labels, n):
    if (
        n < 3
        or not labels
        or any(
            not isinstance(q, dict)
            or set(q) != {"query", "line"}
            or not isinstance(q["query"], str)
            or not q["query"].strip()
            or type(q["line"]) is not int
            or not 1 <= q["line"] <= n
            for q in labels
        )
    ):
        raise ValueError(
            "Each example needs a nonempty query and a valid line number. Include at least three notes."
        )
    if len({q["query"].strip() for q in labels}) != len(labels):
        raise ValueError("Each calibration question must be unique.")


def best(rank, without=None):
    """Removing one line can only change the best two to others within the top three."""
    a, b = [r for r in rank if r[0] != without][:2]
    return {"line": a[0], "score": a[1], "gap": a[1] - b[1]}


def accept(match, rule):
    return match[rule["metric"]] >= rule["threshold"]


def paired(rank, gold, rule):
    match = best(rank)
    hit = match["line"] == gold and accept(match, rule)
    unsupported = accept(best(rank, gold), rule)
    return hit, unsupported


def calibrate(ranks, labels, n):
    """Choose one rule from development examples, with no test answers."""
    check_labels(labels, n)
    examples = []
    for rank, row in zip(ranks, labels, strict=True):
        check_rank(rank, n)
        examples.append((best(rank), best(rank, row["line"]), row["line"]))
    winner = None
    for key in ("score", "gap"):
        # Sweep from reject-all to accept-all. Group ties before scoring a threshold.
        events = {}
        for i, (a, b, gold) in enumerate(examples):
            if a["line"] == gold:
                events.setdefault(a[key], []).append((i, True))
            else:
                events.setdefault(a[key], [])
            events.setdefault(b[key], []).append((i, False))
        good = set()
        bad = set()
        events[3.0] = []
        for t, changes in sorted(events.items(), reverse=True):
            for i, correct in changes:
                if correct:
                    if i not in bad:
                        good.add(i)
                else:
                    good.discard(i)
                    bad.add(i)
            value = (len(good), -len(bad), key == "score", t)
            if winner is None or value > winner:
                winner = value
                result = {
                    "metric": key,
                    "threshold": t,
                    "paired": len(good),
                    "unsupported": len(bad),
                    "examples": len(examples),
                }
    return result


def same_name(question, line, people):
    """Extra check for the bundled archive. Names use the source's exact spelling."""

    def normalize(s):
        return unicodedata.normalize("NFC", s).casefold()

    query = normalize(question)
    hits = []
    for i, person in enumerate(people):
        name = normalize(person[1])
        if name in query and re.search(
            r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", query
        ):
            hits.append(i)
    return hits == [(line - 1) // 2]
