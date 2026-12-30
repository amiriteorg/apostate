# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare joint answers, focused questions and isolated records on the same updates."""

import argparse
from pathlib import Path

import change_study as change
import verdict_study as runner
from change_study import validate
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HERE = change.HERE.parent / "split"
SCHEMA = "apostate-split/1"
LIMIT = change.LIMIT
HOSTS = runner.HOSTS
VIEWS = ("joint", "focus-A", "focus-B", "solo-A", "solo-B")
ARMS = tuple(f"{v}-{a}" for v in VIEWS for a in change.ARMS)
BLOCKS = (6, 12, 12)
MIXED = tuple(f"mix-{i + 1}" for i in range(len(ARMS)))


def examples():
    return validate(read(HERE / "claims.json"))


def question(case, view, arm):
    if view == "joint":
        return change.question(case, arm)
    mode, label = view.split("-")
    notes = [
        f"{k}: {change.note(case, n)}"
        for k, n in zip("AB", change.values(case, arm), strict=True)
        if mode == "focus" or k == label
    ]
    return "\n".join(
        [
            *notes,
            f"Claim: {change.claim(case)}",
            f"Use only record {label}. Is the claim true for that record? Reply with exactly YES or NO.",
        ]
    )


def questions(cases):
    return [[question(c, v, a) for v in VIEWS for a in change.ARMS] for c in cases]


def plan(tok, device, rows):
    """Shuffle repeat neighbours within each method, keeping width, row and mask."""
    layout, primary, repeats = {}, [], []
    start = 0
    for count in BLOCKS:
        band = slice(start, start + count)
        ids, calls = runner.balanced_plan(
            tok, device, [r[band] for r in rows], ARMS[band], MIXED[band], []
        )
        layout.update(ids)
        primary.extend(calls[:count])
        repeats.extend(calls[count:])
        start += count
    for variants in zip(*layout.values(), strict=True):
        check_inputs(variants)
    return layout, primary + repeats


def check_inputs(variants):
    """An isolated prompt must be identical when only the other record changes."""
    for offset, view in enumerate(VIEWS):
        prompts = dict(
            zip(change.ARMS, variants[6 * offset : 6 * offset + 6], strict=True)
        )
        for u, v, k in change.EDGES:
            diff = sum(a != b for a, b in zip(prompts[u], prompts[v], strict=True))
            if diff != int(view != "solo-" + "AB"[1 - k]):
                raise ValueError(f"{view} has unexpected token changes for {u} to {v}.")


def identity(host):
    data = runner.identity(host)
    cases = examples()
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


def run(folder, cases, compute, limit, out, resume=False, host=None):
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
    publish(
        args.out / "run.json",
        run(args.model, cases, cfg, LIMIT, args.out, args.resume, args.host),
    )
    print("Saved", args.out / "run.json")
