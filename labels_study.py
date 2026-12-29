# SPDX-License-Identifier: AGPL-3.0-or-later
"""Change the order of two facts independently of the order of two answers."""

import argparse
from pathlib import Path

import once_study as prior
import verdict_study as runner
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HOSTS = runner.HOSTS
HERE = prior.HERE.parent / "labels"
SCHEMA = "apostate-labels/1"
LIMIT = prior.LIMIT
METHODS = ("plain", "label", "cross")
VIEWS = tuple(v for m in METHODS for v in (m, m + "_rev"))
ARMS = tuple(f"{v}-{k}" for v in VIEWS for k in "ABC")
MIXED = prior.MIXED
BLOCKS = prior.BLOCKS
validate = prior.validate
INSTRUCTION = (
    "Use only the note. For each number separately, is the claim true? "
    "Replace each X with YES or NO. Reply in this format only: {a} X {b} X"
)


def examples():
    return validate(read(HERE / "claims.json"))


def order(case, view, letter):
    """The note can switch independently of the requested answer order."""
    if view not in VIEWS:
        raise ValueError("Unknown order.")
    values = case["options"][letter]
    return values[::-1] if view.endswith("_rev") != view.startswith("cross") else values


def instruct(cases, text):
    """Replace only the final labelled instruction, preserving the control prompts."""
    rest = text.replace("{a}", "", 1).replace("{b}", "", 1)
    if (
        "{" in rest
        or "}" in rest
        or text.find("{a}") < 0
        or text.find("{b}") < text.find("{a}")
    ):
        raise ValueError("Include {a} then {b} exactly once, with no other braces.")
    return [{**c, "instruction": text} for c in cases]


def question(case, view, letter):
    a, b = order(case, view, letter)
    prompt = prior.question(case, "back" if view.endswith("_rev") else "both", letter)
    if view.startswith("plain"):
        return prompt
    return (
        prompt.rsplit("\n", 1)[0]
        + "\n"
        + case.get("instruction", INSTRUCTION)
        .replace("{a}", str(a))
        .replace("{b}", str(b))
    )


def questions(cases):
    return [[question(c, v, k) for v in VIEWS for k in "ABC"] for c in cases]


def plan(tok, device, rows):
    """Keep row and mask fixed between both note orders and both label orders."""
    layout, primary, repeats = {}, [], []
    start = 0
    for size in BLOCKS:
        band = slice(start, start + size)
        ids, batches = runner.balanced_plan(
            tok, device, [r[band] for r in rows], ARMS[band], MIXED[band], []
        )
        layout.update(ids)
        primary.extend(batches[:size])
        repeats.extend(batches[size:])
        start += size
    return layout, primary + repeats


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
