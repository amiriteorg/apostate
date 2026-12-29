# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keep a claim fixed and change one fact across three possible answers."""

import argparse
from itertools import combinations
from pathlib import Path

import verdict_study as prior
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HERE = prior.HERE.parent / "uncertainty"
HOSTS = prior.HOSTS
KEYS = ("YES", "NO", "UNKNOWN")
HINTS = prior.HINTS
ARMS = tuple(f"{k}-{h}" for k in KEYS for h in HINTS)
MIXED = tuple(f"mix-{i + 1}" for i in range(len(ARMS)))
SCHEMA = "apostate-uncertainty/1"


def validate(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("Provide a nonempty JSON list of claims.")
    required = {"claim", "note", *KEYS}
    for n, c in enumerate(cases, 1):
        if (
            not isinstance(c, dict)
            or not required <= c.keys() <= required | {"reason"}
            or any(not isinstance(v, str) or not v.strip() for v in c.values())
            or c["note"].count("{fact}") != 1
            or len({c[k].strip() for k in KEYS}) != 3
        ):
            raise ValueError(
                f"Claim {n} needs a fixed claim, one {{fact}} in its note, and distinct YES, NO and UNKNOWN values."
            )
    return cases


def examples():
    return validate(read(HERE / "claims.json"))


def questions(cases):
    return [
        [
            prior.question(
                {"note": c["note"].replace("{fact}", c[key]), "claim": c["claim"]},
                "first",
                hint,
            )
            for key in KEYS
            for hint in HINTS
        ]
        for c in validate(cases)
    ]


def plan(tok, device, rows):
    changes = [(i + 1, i + 2) for i in range(0, 9, 3)]
    for j in range(3):
        changes.extend(combinations(range(j, 9, 3), 2))
    return prior.balanced_plan(tok, device, rows, ARMS, MIXED, changes)


def identity(host):
    data = prior.identity(host)
    cases = examples()
    return {
        **data,
        "format": SCHEMA,
        "cases": fingerprint(cases),
        "questions": fingerprint(questions(cases)),
        "settings": {**data["settings"], "batch_size": len(cases)},
    }


def run(folder, cases, compute, limit, out, resume=False, host=None):
    return prior.run_grid(
        folder,
        cases,
        compute,
        limit,
        out,
        resume,
        schema=SCHEMA,
        rows=questions(cases),
        prepare=plan,
        registered=(identity(host), HERE) if host else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cases = examples()
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", len(cases), 6)
    result = run(args.model, cases, cfg, prior.LONG, args.out, args.resume, args.host)
    publish(args.out / "run.json", result)
    print("Saved", args.out / "run.json")
