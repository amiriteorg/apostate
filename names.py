# SPDX-License-Identifier: AGPL-3.0-or-later
"""Does a model recognize a contradiction under either of a person's names?"""

import partial_or
import roster_brief
import roster_study
from protocol import ROOT
from rerank import read

HERE = ROOT / "research/names"
HINT = " A different label for the same person means NO. A missing label means UNKNOWN. Two names for one person share a label."
PHASES = ("original", "edited", "removed", "reloaded")
LABELS = partial_or.WORDS
BATCH = 24
LIMIT = 12


def prompt(record, claim, hint=False):
    return (
        partial_or.prompt(record, claim) + (HINT if hint else "") + roster_brief.SUFFIX
    )


def examples(*, practice=False, hint=False):
    """Column-major batches. Change the name in the claim or a single recorded fact."""
    rows = read(HERE / ("practice.json" if practice else "cases.json"))
    result = {}
    for i, c in enumerate(rows):
        target, alias, swap, other = c["names"]
        a, b = c["claim"], c["alternative"]
        rule = f"This list is incomplete. Each person has one label for {c['topic']}. Labels are distinct. People can share a label."
        if not practice:
            pair = (alias, target) if i % 2 else (target, alias)
            rule += f" {pair[0]} and {pair[1]} are the same person."
        for who in [target] if practice else [target, alias]:
            for k, (subject, fact, label) in enumerate(
                [
                    (target, a, "YES"),
                    (target, b, "NO"),
                    (swap, b, "UNKNOWN"),
                    (swap, a, "UNKNOWN"),
                ]
            ):
                if not practice and k == 3:
                    continue
                entries = [subject + " " + fact, other + " " + (a if i // 4 % 2 else b)]
                if i // 2 % 2:
                    entries.reverse()
                q = prompt(" ".join([rule, *entries]), who + " " + a, hint)
                slot = k if practice else (k + i) % 3
                col = ("name" if who == target else "alias") + "-" + str(slot + 1)
                result.setdefault(col, []).append((q, label))
    return result


def practice():
    return [pair for rows in examples(practice=True).values() for pair in rows]


def controls():
    skills = read(HERE.parent / "preserve/example.json")["test"]
    numbers = []
    for i, thing in enumerate(
        ["tiles", "bags", "coins", "socks", "cups", "pins", "pens", "jars"]
    ):
        n = i + 2
        for fact, key in [
            (str(n), "YES"),
            (str(n + 1), "NO"),
            (f"either {n} or {n + 1}", "UNKNOWN"),
        ]:
            p = prompt(
                f"A box contains {fact} {thing}.",
                f"The box contains exactly {n} {thing}.",
            )
            numbers.append((p, key))
    return {"numbers": numbers, "skills": [tuple(x) for x in skills]}


def groups():
    # Keep both the order and the actual batch neighbours from the earlier study.
    prior = {}
    for c in roster_study.examples():
        for k, side in enumerate(partial_or.SIDES):
            for j in range(8):
                p = roster_study.question(c, j, side) + roster_brief.SUFFIX
                prior.setdefault(f"{side}-{j + 1}", []).append(
                    (p, roster_study.key(c, j)[k])
                )
    return {**prior, **examples(), **controls()}
