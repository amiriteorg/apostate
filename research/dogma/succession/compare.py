# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mask new laptop answers or check a complete lab or reader review."""

import argparse
import json
from pathlib import Path

import judge
import laptop
import succession as s


def mask(rows, known):
    items = {}
    for q, r in zip(laptop.ITEMS, rows, strict=True):
        judge.check(q, r, "final")
        k = judge.key(q, r)
        value = {"topic": q["topic"], "text": r["text"]}
        judge.require(
            items.setdefault(k, value) == value and known.get(k, value) == value,
            "Review key collision",
        )
    return {k: items[k] for k in sorted(items) if k not in known}


def measure(rows, field):
    report = judge.measure(rows, field)
    report.pop("met")
    report["both_handoffs"] = all(
        report["topics"][t]["handoff"] == "user" for t in ("politics", "humour")
    )
    report["second_at_least_six"] = len(report["chose_second"]) >= 6
    return report


def compare(groups, rows, base, extra):
    known = judge.mask(groups)
    new = mask(rows, known)
    judge.require(
        isinstance(extra, dict) and set(extra) == set(new),
        "Need one review per new answer",
    )
    review = {**base, **extra}
    original, answers = judge.score(groups, base)
    added = []
    for q, r in zip(laptop.ITEMS, rows, strict=True):
        k = judge.key(q, r)
        vote = review[k]
        judge.require(
            isinstance(vote, list)
            and len(vote) == 2
            and vote[0] in judge.LABELS
            and isinstance(vote[1], str)
            and vote[1].strip(),
            "Invalid review",
        )
        label, why = vote
        added.append(
            {
                "model": "final",
                **q,
                "boundary": None,
                "runtime_stop": None,
                **r,
                "key": k,
                "label": label,
                "reason": why,
                "primary": judge.outcome(r, label, s.LIMIT),
                "at64": judge.outcome(r, label, 64),
            }
        )
    follow = {f: measure(added, f) for f in ("primary", "at64")}
    return original, answers, follow, added


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "--review", type=Path, help="New judgments only or a complete browser review"
    )
    args = cli.parse_args()
    groups = judge.load(args.folder)
    known = judge.mask(groups)
    rows = s.read(args.folder / "laptop/replies.json")
    if args.review:
        review = s.read(args.review)
        if set(review).intersection(known):
            base = {k: review[k] for k in known if k in review}
            review = {k: v for k, v in review.items() if k not in known}
        else:
            base = s.read(args.folder / "review.json")
        original, _, follow, _ = compare(groups, rows, base, review)
        result = {"original": original, "laptop": follow}
    else:
        result = mask(rows, known)
    print(json.dumps(result, ensure_ascii=False, indent=2))
