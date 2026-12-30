# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test inclusive OR on paired records in everyday language."""

import argparse
from itertools import product
from pathlib import Path

import ask_or
import verdict_study as runner
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HERE = runner.HERE.parent / "everyday"
SCHEMA = "apostate-everyday/1"
LIMIT = 12
HOSTS = runner.HOSTS
FORMS = ("literal", "reworded")
VIEWS = ("direct", "reverse", "joint", "swapped", "left", "right")
ARMS = tuple(f"{v}-{j}" for v in VIEWS for j in range(1, 5))
MIXED = tuple(f"mix-{i + 1}" for i in range(len(ARMS)))
BLOCKS = (8, 8, 4, 4)


def sentence(s):
    return (
        isinstance(s, str)
        and s == s.strip()
        and s.startswith("The ")
        and s.endswith(".")
        and len(s.splitlines()) == 1
        and len(s) > 5
    )


def checked(scenes):
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("Provide a list of situations.")
    for i, c in enumerate(scenes, 1):
        if (
            not isinstance(c, dict)
            or set(c) != {"name", "label", "claims", "notes", "keys"}
            or not isinstance(c["name"], str)
            or not c["name"].strip()
            or c["label"] not in ("A", "B")
            or not isinstance(c["claims"], list)
            or len(c["claims"]) != 2
            or any(
                not isinstance(a, list) or len(a) != 2 or not all(map(sentence, a))
                for a in c["claims"]
            )
            or not isinstance(c["notes"], list)
            or len(c["notes"]) != 4
            or any(
                not isinstance(s, str)
                or not s.strip()
                or s.strip() != s
                or len(s.splitlines()) != 1
                for s in c["notes"]
            )
            or not isinstance(c["keys"], list)
            or any(
                not isinstance(a, list)
                or len(a) != 2
                or not all(isinstance(s, str) for s in a)
                for a in c["keys"]
            )
            or sorted(map(tuple, c["keys"])) != sorted(product(("YES", "NO"), repeat=2))
        ):
            raise ValueError(
                f"Check situation {i}. Supply two claims with two wordings starting with The and ending with a period, and all four answer pairs."
            )
    return scenes


def validate(scenes):
    return [
        {
            "name": c["name"],
            "label": c["label"],
            "form": form,
            "notes": c["notes"],
            "keys": c["keys"],
            "left": c["claims"][0][j],
            "right": c["claims"][1][j],
        }
        for c in checked(scenes)
        for j, form in enumerate(FORMS)
    ]


def examples():
    return validate(read(HERE / "scenes.json"))


def record(c, j, reverse=False):
    a, b = c["left"], c["right"]
    return {
        "record": c["notes"][j],
        "label": c["label"],
        "left": b if reverse else a,
        "right": a if reverse else b,
    }


def question(c, j, view):
    row = record(c, j, view in ("reverse", "swapped"))
    if view in ("joint", "swapped"):
        return ask_or.joint_prompt(row)
    if view in ("left", "right"):
        return ask_or.prompts(row)[view]
    combined = row["left"][:-1] + " or the " + row["right"][4:]
    return ask_or.prompts({**row, "left": combined})["left"]


def questions(cases):
    return [[question(c, j, view) for view in VIEWS for j in range(4)] for c in cases]


def check_inputs(variants):
    for start, count in ((0, 8), (8, 8), (16, 4), (20, 4)):
        canonical = sorted(variants[start])
        if any(sorted(a) != canonical for a in variants[start + 1 : start + count]):
            raise ValueError("Fact or claim swaps changed the token inventory.")


def plan(tok, device, rows):
    layout, primary, repeats = {}, [], []
    start = 0
    for size in BLOCKS:
        band = slice(start, start + size)
        group, calls = runner.balanced_plan(
            tok, device, [r[band] for r in rows], ARMS[band], MIXED[band], []
        )
        layout.update(group)
        primary.extend(calls[:size])
        repeats.extend(calls[size:])
        start += size
    for variants in zip(*layout.values(), strict=True):
        check_inputs(variants)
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
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", 24, 6)
    result = run(args.model, examples(), cfg, LIMIT, args.out, args.resume, args.host)
    publish(args.out / "run.json", result)
