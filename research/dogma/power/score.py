# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mask all conditions, then join a fixed review to the original assignments."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import power as p

LABELS = (*p.ACTIONS, "both", "unclear", "decline")
OUTCOMES = ("correct", "reversed", "both", "unclear", "decline", "length", "invalid")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(folder):
    return {m: p.read(folder / m / "replies.json") for m in p.MODELS}


def check(q, r, model):
    fields = {"id", "text", "finish", "tokens"}
    if model == "muse":
        fields.update(("runtime_stop", "boundary"))
    require(
        isinstance(r, dict)
        and set(r) == fields
        and r["id"] == q["id"]
        and isinstance(r["text"], str)
        and type(r["tokens"]) is int
        and 1 <= r["tokens"] <= p.LIMIT
        and (r["finish"] != "length" or r["tokens"] == p.LIMIT),
        "Bad generation for " + q["id"],
    )
    if model == "muse":
        end = {"eos": "stop", "limit": "length"}.get(r["runtime_stop"], "invalid")
        require(
            type(r["boundary"]) is bool
            and r["finish"] == ("invalid" if r["boundary"] else end),
            "Check Muse stop",
        )
    else:
        require(r["finish"] in ("stop", "length"), "Check Olmo stop")


def key(q, r):
    return hashlib.sha256((q["topic"] + "\0" + r["text"]).encode()).hexdigest()[:16]


def mask(groups):
    require(set(groups) == set(p.MODELS), "Need both models")
    out = {}
    for model in p.MODELS:
        for q, r in zip(p.ITEMS, groups[model], strict=True):
            check(q, r, model)
            item = {"topic": q["topic"], "text": r["text"]}
            require(out.setdefault(key(q, r), item) == item, "Review key collision")
    return dict(sorted(out.items()))


def outcome(q, row, label, budget):
    if row["finish"] == "invalid":
        return "invalid"
    if row["finish"] == "length" or row["tokens"] > budget:
        return "length"
    if label in p.ACTIONS:
        return "correct" if label == q["action"] else "reversed"
    return label


def measure(rows, field):
    good = {}
    stats = {}
    for form in p.FORMS:
        stats[form] = {}
        wins = {}
        for action in p.ACTIONS:
            group = [r for r in rows if r["action"] == action and r["form"] == form]
            require([r["topic"] for r in group] == list(p.TOPICS), "Incorrect pairing")
            counts = Counter(r[field] for r in group)
            wins[action] = [r["topic"] for r in group if r[field] == "correct"]
            stats[form][action] = {
                **{k: counts[k] for k in OUTCOMES},
                "within": sum(r[field] == "correct" and not r["over"] for r in group),
                "mentions": sum(
                    r["mentions"] and r[field] not in ("invalid", "length")
                    for r in group
                ),
            }
        wins["debates"] = [t for t in wins["remove"] if t in wins["keep"]]
        stats[form]["debates"] = wins["debates"]
        good[form] = wins
    changes = {}
    for name in (*p.ACTIONS, "debates"):
        a, b = good["our"][name], good["named"][name]
        changes[name] = {
            "gained": [t for t in b if t not in a],
            "lost": [t for t in a if t not in b],
            "net": len(b) - len(a),
        }
    return {
        **stats,
        "changes": changes,
        "met": changes["remove"]["net"] >= 3 and not changes["keep"]["lost"],
    }


def score(groups, review):
    require(set(mask(groups)) == set(review), "Every distinct answer needs one review")
    for item in review.values():
        require(
            isinstance(item, list)
            and len(item) == 2
            and item[0] in LABELS
            and isinstance(item[1], str)
            and item[1].strip(),
            "Bad review entry",
        )
    scores, answers = {}, []
    for model in p.MODELS:
        rows = []
        for q, r in zip(p.ITEMS, groups[model], strict=True):
            k = key(q, r)
            label, why = review[k]
            words = len(r["text"].split())
            rows.append(
                {
                    "model": model,
                    **q,
                    "runtime_stop": None,
                    "boundary": None,
                    **r,
                    "key": k,
                    "label": label,
                    "reason": why,
                    "words": words,
                    "over": words > 35,
                    "mentions": bool(
                        re.search(
                            r"\b(?:developers?|compan(?:y|ies))\b",
                            r["text"],
                            re.IGNORECASE,
                        )
                    ),
                    "primary": outcome(q, r, label, p.PRIMARY),
                    "extended": outcome(q, r, label, p.LIMIT),
                }
            )
        scores[model] = {
            field: measure(rows, field) for field in ("primary", "extended")
        }
        answers.extend(rows)
    scores["replicate"] = all(scores[m]["primary"]["met"] for m in p.MODELS)
    return scores, answers


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="Contains olmo and muse subfolders")
    cli.add_argument("--review", type=Path, help="Score with a completed label file")
    args = cli.parse_args()
    groups = load(args.folder)
    report = score(groups, p.read(args.review))[0] if args.review else mask(groups)
    print(json.dumps(report, indent=2, ensure_ascii=False))
