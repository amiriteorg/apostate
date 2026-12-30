# SPDX-License-Identifier: AGPL-3.0-or-later
"""Change one name in a partial list. Does a missing fact count as false?"""

import argparse
from pathlib import Path

import partial_or
import verdict_study as runner
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HERE = runner.HERE.parent / "roster"
SCHEMA = "apostate-roster/1"
LIMIT = 12
HOSTS = runner.HOSTS
VIEWS = ("direct", *partial_or.SIDES)
ARMS = tuple(f"{v}-{j}" for v in VIEWS for j in range(1, 9))
MIXED = tuple(f"mix-{i + 1}" for i in range(len(ARMS)))
BLOCKS = (8, 8, 8)


def validate(cases):
    def group(xs, n):
        return (
            isinstance(xs, list)
            and len(xs) == n
            and all(map(partial_or.line, xs))
            and len({x.casefold() for x in xs}) == n
        )

    if not isinstance(cases, list) or not cases:
        raise ValueError("Supply a list of situations.")
    for i, c in enumerate(cases, 1):
        if (
            not isinstance(c, dict)
            or set(c) != {"name", "names", "facts", "rule", "target", "first", "mask"}
            or not partial_or.line(c["name"])
            or not partial_or.line(c["rule"])
            or not group(c["names"], 3)
            or not group(c["facts"], 4)
            or any(not f.endswith(".") for f in c["facts"])
            or c["target"] not in partial_or.SIDES
            or c["first"] not in partial_or.SIDES
            or type(c["mask"]) is not int
            or c["mask"] not in range(8)
        ):
            raise ValueError(
                f"Check situation {i}. Use three distinct names, four different facts ending with periods, two sides and a mask from 0 to 7."
            )
    return cases


def examples():
    return validate(read(HERE / "scenes.json"))


def record(c, j):
    """The three independent switches change the name, its fact and the other fact."""
    switches = j ^ c["mask"]
    target = partial_or.SIDES.index(c["target"])
    names = c["names"]
    facts = c["facts"]
    entries = []
    for i in range(2):
        absent = i == target and switches & 1
        matches = switches & (2 if i == target else 4)
        entries.append([names[2 if absent else i], facts[2 * i + int(not matches)]])
    if c["first"] == "right":
        entries.reverse()
    return {
        "rule": c["rule"],
        "entries": entries,
        "left": [names[0], facts[0]],
        "right": [names[1], facts[2]],
    }


def key(c, j):
    state = j ^ c["mask"]
    target = "UNKNOWN" if state & 1 else "YES" if state & 2 else "NO"
    other = "YES" if state & 4 else "NO"
    return (target, other) if c["target"] == "left" else (other, target)


def question(c, j, view):
    fields = partial_or.roster(record(c, j))
    claim = (
        fields["left"][:-1] + " or " + fields["right"]
        if view == "direct"
        else fields[view]
    )
    return partial_or.prompt(fields["record"], claim)


def questions(cases):
    return [[question(c, j, v) for v in VIEWS for j in range(8)] for c in cases]


def check_inputs(variants):
    for start in range(0, len(ARMS), 8):
        group = variants[start : start + 8]
        for j, seq in enumerate(group):
            for bit in (1, 2, 4):
                if (
                    not j & bit
                    and sum(x != y for x, y in zip(seq, group[j ^ bit], strict=True))
                    != 1
                ):
                    raise ValueError(
                        "Each name or assignment swap must change one token."
                    )


def plan(tok, device, rows):
    layout, primary, repeats = {}, [], []
    for start in range(0, len(ARMS), 8):
        b = slice(start, start + 8)
        group, calls = runner.balanced_plan(
            tok, device, [r[b] for r in rows], ARMS[b], MIXED[b], []
        )
        layout.update(group)
        primary.extend(calls[:8])
        repeats.extend(calls[8:])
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
