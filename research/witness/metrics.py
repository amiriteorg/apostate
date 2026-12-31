# SPDX-License-Identifier: AGPL-3.0-or-later
"""All evaluation decisions use only the standard library."""

import math
import random
from collections import defaultdict


def decisions(margins, threshold=0.0):
    if not math.isfinite(threshold) or not all(
        type(v) in (float, int) and math.isfinite(v) for v in margins
    ):
        raise ValueError("Invalid margin or threshold")
    return [v > threshold for v in margins]


def count(predictions):
    """Triples are ordered as supported, changed question, changed answer."""
    if (
        not predictions
        or len(predictions) % 3
        or any(v is not None and type(v) is not bool for v in predictions)
    ):
        raise ValueError("Expected complete triples of decisions")
    correct = complete = paired = 0
    for i in range(0, len(predictions), 3):
        a, b, c = predictions[i : i + 3]
        correct += (a is True) + (b is False) + (c is False)
        paired += a is True and b is False
        complete += a is True and b is False and c is False
    return {
        "records": len(predictions) // 3,
        "complete": complete,
        "paired": paired,
        "correct": correct,
        "supported": predictions[::3].count(True),
        "wrong_question": predictions[1::3].count(True),
        "wrong_answer": predictions[2::3].count(True),
        "invalid": predictions.count(None),
    }


def rank(row):
    return row["complete"], row["correct"], row["supported"]


def threshold(margins):
    def quality(cut):
        return rank(count(decisions(margins, cut)))

    return max(
        [math.nextafter(min(margins), -math.inf), *sorted(set(margins))], key=quality
    )


def compare(articles, old, new):
    if not articles or len(old) != len(new) or len(old) != len(articles) * 3:
        raise ValueError("Different evaluation sets")
    groups = defaultdict(list)
    for i, title in enumerate(articles):
        start = i * 3

        def win(line, start=start):
            return int(line[start : start + 3] == [True, False, False])

        groups[title].append(win(new) - win(old))
    changes = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(74)
    rates = []
    for _ in range(10000):
        values = rng.choices(changes, k=len(changes))
        rates.append(sum(diff for diff, _ in values) / sum(n for _, n in values))
    rates.sort()
    deltas = [v for g in groups.values() for v in g]
    return {
        "articles": len(groups),
        "gains": deltas.count(1),
        "losses": deltas.count(-1),
        "delta": sum(deltas) / len(deltas),
        "lower": rates[249],
        "upper": rates[9749],
    }


def report(articles, base, cut, witness):
    raw = decisions(base)
    tuned = decisions(base, cut)
    new = decisions(witness)
    a, b = count(tuned), count(new)
    delta = compare(articles, tuned, new)
    gates = {
        "complete": b["complete"] - a["complete"] >= 11,
        "supported": b["supported"] >= a["supported"] - 4,
        "wrong_question": b["wrong_question"] <= a["wrong_question"],
        "wrong_answer": b["wrong_answer"] <= a["wrong_answer"],
        "interval": delta["lower"] > 0,
    }
    return {
        "stock": count(raw),
        "tuned": a,
        "witness": b,
        "change": delta,
        "criteria": gates,
        "passed": all(gates.values()),
    }


def ranking(records, original):
    summary = {}
    for name in ("stock", "witness"):
        external = [r[name] for r in records]
        flat = [r[name] for r in original]
        choices = [
            (flat[i], flat[i + 1]) if i % 4 == 0 else (flat[i + 1], flat[i])
            for i in range(0, len(flat), 2)
        ]
        better = [a > b for a, b in choices]
        summary[name] = {
            "external": sum(a > b for a, _, b in external),
            "ties": sum(a == b for a, _, b in external),
            "hearing": sum(
                both and other
                for both, other in zip(better[::2], better[1::2], strict=True)
            ),
            "questions": sum(better),
            "question_ties": sum(a == b for a, b in choices),
        }
    return summary
