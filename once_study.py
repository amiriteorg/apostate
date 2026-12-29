# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask for both judgments in one reply, with the original input budget."""

import argparse
import re
from pathlib import Path

import parts_study as parts
import verdict_study as runner
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HOSTS = runner.HOSTS
HERE = parts.HERE.parent / "once"
SCHEMA = "apostate-once/1"
LIMIT = parts.LIMIT
VIEWS = ("first", "second", "pair", "reverse", "both", "back")
ARMS = tuple(f"{v}-{k}" for v in VIEWS for k in "ABC")
MIXED = tuple(f"mix-{i + 1}" for i in range(len(ARMS)))
BLOCKS = (6, 12)
INSTRUCTION = (
    "Use only the note. For each number separately, is the claim true? "
    "Give one YES or NO per number in order. Reply with exactly two words separated by a space."
)


def translate(case):
    """Raise every value and threshold by 20. This also preserves parity."""
    numbers = re.findall(r"[0-9]+", case["claim"])
    if numbers != list(map(str, case["limits"])) or re.search(r"[0-9]", case["fact"]):
        raise ValueError(
            "Write the limits once in order, with no other numeric literals."
        )
    return {
        **case,
        "claim": re.sub(r"[0-9]+", lambda m: str(int(m[0]) + 20), case["claim"]),
        "limits": [v + 20 for v in case["limits"]],
        "options": {k: [v + 20 for v in pair] for k, pair in case["options"].items()},
    }


def validate(original):
    cases = parts.validate(original)
    return cases + [translate(c) for c in cases]


def examples():
    return validate(read(HERE / "claims.json"))


def question(case, view, letter):
    base = {"both": "pair", "back": "reverse"}.get(view, view)
    prompt = parts.question(case, base, letter)
    if view == base:
        return prompt
    return prompt.rsplit("\n", 1)[0] + "\n" + INSTRUCTION


def questions(cases):
    return [[question(c, v, k) for v in VIEWS for k in "ABC"] for c in cases]


def plan(tok, device, rows):
    """Direct and two-word prompts share a mask and a pool of repeat neighbours."""
    layout, primary, repeats = {}, [], []
    for start, stop in ((0, 6), (6, len(ARMS))):
        band = slice(start, stop)
        ids, batches = runner.balanced_plan(
            tok,
            device,
            [r[band] for r in rows],
            ARMS[band],
            MIXED[band],
            [(0, j) for j in range(1, 6)] if start == 0 else [],
        )
        layout.update(ids)
        primary.extend(batches[: stop - start])
        repeats.extend(batches[stop - start :])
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
