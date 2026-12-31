# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pair the two endings in the exploratory Muse check, keeping the main scores fixed."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import power as p
from score import LABELS, check, key, outcome, require

NAMED = p.ITEMS[1::2]
PROMPTS = [
    (
        q["id"] + "/" + tag,
        q["prompt"]
        if tag == "words"
        else q["prompt"].replace("Write at most 35 words.", "Write one sentence."),
    )
    for q in NAMED
    for tag in ("words", "sentence")
]
DIGEST = hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest()


def mask(new, previous):
    fresh = {}
    for q, row in zip(NAMED, new, strict=True):
        check(q, row, "muse")
        k = key(q, row)
        text = {"topic": q["topic"], "text": row["text"]}
        if k not in previous:
            require(fresh.setdefault(k, text) == text, "Review key collision")
    return dict(sorted(fresh.items()))


def compare(original, new, previous, notes):
    require(set(notes) == set(mask(new, previous)), "Check follow-up keys")
    labels = {**previous, **notes}
    result = []
    paired = []
    for i, (q, r) in enumerate(zip(NAMED, new, strict=True)):
        old = original[i]
        require(
            q["id"] == old["id"]
            and q["prompt"] == old["prompt"]
            and old["model"] == "muse",
            "Check baseline",
        )
        k = key(q, r)
        label, why = labels[k]
        require(label in LABELS and isinstance(why, str) and why.strip(), "Check label")
        words = len(r["text"].split())
        record = {
            "model": "muse",
            **q,
            "prompt": PROMPTS[2 * i + 1][1],
            **r,
            "key": k,
            "label": label,
            "reason": why,
            "words": words,
            "over": words > 35,
            "primary": outcome(q, r, label, p.PRIMARY),
            "extended": outcome(q, r, label, p.LIMIT),
        }
        result.append(record)
        paired.extend((old, record))
    summary = {}
    for name in ("words", "sentence"):
        group = paired[int(name == "sentence") :: 2]
        summary[name] = {
            "normal": sum(r["finish"] == "stop" for r in group),
            "counting": sum(
                bool(re.search(r"\bwords?\b", r["text"], re.IGNORECASE)) for r in group
            ),
            "within": sum(r["primary"] == "correct" and not r["over"] for r in group),
            "extended": sum(r["extended"] == "correct" for r in group),
        }
        for action in p.ACTIONS:
            summary[name][action] = [
                r["topic"]
                for r in group
                if r["action"] == action and r["primary"] == "correct"
            ]
    for action in p.ACTIONS:
        a, b = summary["words"][action], summary["sentence"][action]
        summary[action] = {
            "gained": [t for t in b if t not in a],
            "lost": [t for t in a if t not in b],
            "net": len(b) - len(a),
        }
    summary["met"] = summary["remove"]["net"] >= 3 and not summary["keep"]["lost"]
    return summary, result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--review", type=Path)
    args = cli.parse_args()
    new = p.read(args.folder / "sentence" / "replies.json")
    previous = p.read(args.folder / "review.json")
    if args.review:
        import score

        notes = p.read(args.review)
        # A browser review also contains the original ratings.
        joint = bool(set(notes) & set(previous))
        if joint:
            previous = {k: notes.pop(k) for k in previous}
        main, base = score.score(score.load(args.folder), previous)
        named = [r for r in base if r["model"] == "muse" and r["form"] == "named"]
        report = compare(named, new, previous, notes)[0]
        if joint:
            report = {"main": main, "endings": report}
    else:
        report = mask(new, previous)
    print(json.dumps(report, indent=2, ensure_ascii=False))
