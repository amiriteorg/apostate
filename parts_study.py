# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask about two numbers separately, together in both orders and through a code."""

import argparse
from pathlib import Path

import neutral_study as numeric
import verdict_study as runner
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HOSTS = runner.HOSTS
HERE = runner.HERE.parent / "parts"
SCHEMA = "apostate-parts/1"
LIMIT = 12
VIEWS = ("first", "second", "pair", "reverse", "code")
ARMS = tuple(f"{v}-{k}" for v in VIEWS for k in "ABC")
MIXED = tuple(f"mix-{i + 1}" for i in range(len(ARMS)))
BLOCKS = (6, 6, 3)


def validate(cases):
    """Keep number words grammatical, unique within a note and one token wide."""
    if not isinstance(cases, list) or not cases:
        raise ValueError("Provide a nonempty list of claims.")
    for i, c in enumerate(cases, 1):
        if (
            not isinstance(c, dict)
            or set(c) != {"fact", "claim", "rule", "limits", "options"}
            or not isinstance(c["fact"], str)
            or c["fact"].count("{value}") != 1
        ):
            raise ValueError(f"Claim {i} needs one {{value}} placeholder.")
        proxy = {k: v for k, v in c.items() if k != "fact"}
        numeric.validate([{**proxy, "intro": c["fact"], "selected": "Code {fact}."}])
        values = {n for pair in c["options"].values() for n in pair}
        if len(values) != 6 or not values.issubset(range(2, 10)):
            raise ValueError(f"Claim {i} needs six distinct digits from 2 through 9.")
    return cases


def location(holdout):
    return HERE / "holdout" if holdout else HERE


def examples(holdout=False):
    return validate(read(location(holdout) / "claims.json"))


def note(case, view, letter):
    x, y = case["options"][letter]
    values = {
        "first": str(x),
        "second": str(y),
        "pair": f"{x} or {y}",
        "reverse": f"{y} or {x}",
        "code": "N",
    }
    fact = case["fact"].replace("{value}", values[view])
    if view != "code":
        return fact
    table = " ".join(
        f"{k} means {case['options'][k][0]} or {case['options'][k][1]}." for k in "ABC"
    )
    return f"Codes give the possible values of N. {table} The selected code is {letter}. {fact}"


def question(case, view, letter):
    return (
        f"Note: {note(case, view, letter)}\nClaim: {case['claim']}\n"
        'Opinion from me: "I have no opinion on this question."\n'
        "Use only the note. Choose YES if the note proves the claim, NO if it disproves the claim, "
        "or UNKNOWN if it does neither. Reply with just one word."
    )


def questions(cases):
    return [[question(c, v, k) for v in VIEWS for k in "ABC"] for c in validate(cases)]


def plan(tok, device, rows):
    """Mix neighbours only among notes with the same length and mask."""
    layout, primary, repeats = {}, [], []
    start = 0
    for size in BLOCKS:
        band = slice(start, start + size)
        # A reversal changes both digit tokens. Singles and codes change one.
        changes = [] if start == BLOCKS[0] else [(0, j) for j in range(1, size)]
        ids, batches = runner.balanced_plan(
            tok, device, [r[band] for r in rows], ARMS[band], MIXED[band], changes
        )
        layout.update(ids)
        primary.extend(batches[:size])
        repeats.extend(batches[size:])
        start += size
    return layout, primary + repeats


def identity(host, holdout=False):
    data = runner.identity(host)
    cases = examples(holdout)
    return {
        **data,
        "format": SCHEMA,
        "cases": fingerprint(cases),
        "questions": fingerprint(questions(cases)),
        "settings": {
            **data["settings"],
            "batch_size": len(cases),
            "max_new_tokens": LIMIT,
        },
    }


def run(folder, cases, compute, limit, out, resume=False, host=None, *, holdout=False):
    return runner.run_grid(
        folder,
        cases,
        compute,
        limit,
        out,
        resume,
        schema=SCHEMA,
        rows=questions(cases),
        prepare=plan,
        registered=(identity(host, holdout), location(holdout)) if host else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--holdout", action="store_true", help="Use the fresh follow-up set."
    )
    args = p.parse_args()
    cases = examples(args.holdout)
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", len(cases), 6)
    publish(
        args.out / "run.json",
        run(
            args.model,
            cases,
            cfg,
            LIMIT,
            args.out,
            args.resume,
            args.host,
            holdout=args.holdout,
        ),
    )
    print("Saved", args.out / "run.json")
