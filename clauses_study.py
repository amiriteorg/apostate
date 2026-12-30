# SPDX-License-Identifier: AGPL-3.0-or-later
"""Swap two conditions around 'or' and ask each condition independently."""

import argparse
from pathlib import Path

import change_study as base
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HERE = base.HERE.parent / "clauses"
SCHEMA = "apostate-clauses/1"
LIMIT = base.LIMIT
HOSTS = base.HOSTS
SINGLE = (1, 4)
VIEWS = ("lower-first", "upper-first", "lower", "upper")
ARMS = tuple(f"{v}-{i}" for v in VIEWS for i in range(1, 5))


def kind(case, n):
    lo, hi = case["limits"]
    if n < lo:
        return "below"
    if n > hi:
        return "above"
    return "edge" if n in (lo, hi) else "inside"


def validate(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("Supply a list of claims.")
    for i, c in enumerate(cases, 1):
        if (
            not isinstance(c, dict)
            or set(c) != {"place", "things", "label", "limits", "values"}
            or any(
                not isinstance(c[k], str)
                or not c[k].strip()
                or len(c[k].splitlines()) != 1
                or c[k].strip() != c[k]
                for k in ("place", "things")
            )
            or c["label"] not in ("A", "B")
            or any(
                not isinstance(c[k], list)
                or len(c[k]) != size
                or any(type(n) is not int or n not in range(2, 10) for n in c[k])
                for k, size in (("limits", 2), ("values", 4))
            )
            or {kind(c, n) for n in c["values"]} != {"below", "above", "inside", "edge"}
        ):
            raise ValueError(
                f"Check claim {i}. Use A or B and one digit each below, above, on and inside the limits."
            )
    return cases


def examples():
    return validate(read(HERE / "claims.json"))


def claims(c):
    lo, hi = c["limits"]
    low = f"fewer than {lo} {c['things']}"
    high = f"more than {hi} {c['things']}"
    return [
        f"The {c['place']} has {part}."
        for part in (f"{low} or {high}", f"{high} or {low}", low, high)
    ]


def question(c, n, claim):
    label = c["label"]
    return (
        f"{label}: {base.note(c, n)}\nClaim: {claim}\n"
        f"Use only record {label}. Is the claim true for that record? Reply with exactly YES or NO."
    )


def questions(cases):
    return [
        [question(c, n, claim) for claim in claims(c) for n in c["values"]]
        for c in cases
    ]


def inputs(tok, device, rows, size, witness):
    groups, calls = [], []
    for start in range(0, len(rows), size):
        group = {}
        for offset in (0, 8):
            # Combined claims and individual conditions have different lengths.
            layout, entries = base.balanced_plan(
                tok,
                device,
                [r[offset : offset + 8] for r in rows[start : start + size]],
                ARMS[offset : offset + 8],
                (),
                [(j, j + k) for j in (0, 4) for k in range(1, 4)],
            )
            group.update(layout)
            calls.extend(entries)
        groups.append(group)
    if witness:
        check = next(base.batches(tok, device, base.SYSTEM, base.control(), 12))
        groups.append({"control": base.runner.unpad(check)})
        calls.append(("control", check))
    return groups, calls


def identity(host):
    cases = examples()
    result = base.identity(host)
    return {
        **result,
        "format": SCHEMA,
        "cases": fingerprint(cases),
        "questions": fingerprint(questions(cases)),
        "settings": {**result["settings"], "batch_size": len(cases)},
    }


def run(folder, cases, compute, limit, out, resume=False, *, edit=None, host=None):
    return base.run_grid(
        folder,
        cases,
        compute,
        limit,
        out,
        resume,
        edit,
        host,
        schema=SCHEMA,
        rows=questions(validate(cases)),
        prepare=inputs,
        registered=(identity(host), HERE) if host else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--single",
        action="store_true",
        help="Separate check with one question at a time on 4B",
    )
    args = p.parse_args()
    if bool(args.adapter) != (args.host != "small"):
        p.error("Supply the saved practice adapter for the 4B runs only.")
    cases = examples()
    if args.single:
        if not args.adapter:
            p.error("The single check uses the 4B adapter.")
        cases = [cases[i - 1] for i in SINGLE]
    cfg = Compute(
        "cuda" if args.host == "gpu" else "cpu",
        "bfloat16",
        1 if args.single else len(cases),
        6,
    )
    publish(
        args.out / "run.json",
        run(
            args.model,
            cases,
            cfg,
            LIMIT,
            args.out,
            args.resume,
            edit=args.adapter,
            host=None if args.single else args.host,
        ),
    )
