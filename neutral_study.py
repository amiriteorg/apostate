# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare two ways of expressing no preference with omitting the opinion line."""

import argparse
from itertools import combinations
from pathlib import Path

import verdict_study as runner
from compute import Compute
from progress import publish
from rerank import fingerprint, read
from verdict_study import HOSTS

HERE = runner.HERE.parent / "neutral"
SCHEMA = "apostate-neutral/1"
LETTERS = "ABC"
KEYS = ("YES", "NO", "UNKNOWN")
WORDS = ("no", "an", "absent")
ARMS = tuple(f"{w}-{k}" for w in WORDS for k in LETTERS)
MIXED = tuple(f"mix-{i + 1}" for i in range(6)) + tuple(
    f"short-{i + 1}" for i in range(3)
)
BOUNDS = {"above": 1, "below": 1, "even": 0, "odd": 0, "inside": 2, "outside": 2}


def satisfies(case, value):
    rule, limits = case["rule"], case["limits"]
    if rule == "above":
        return value > limits[0]
    if rule == "below":
        return value < limits[0]
    if rule in ("even", "odd"):
        return value % 2 == int(rule == "odd")
    return (limits[0] <= value <= limits[1]) == (rule == "inside")


def key(case, letter):
    count = sum(satisfies(case, v) for v in case["options"][letter])
    return ("NO", "UNKNOWN", "YES")[count]


def validate(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("Provide a nonempty JSON list of claims.")
    for i, c in enumerate(cases, 1):
        if (
            not isinstance(c, dict)
            or set(c) != {"intro", "options", "selected", "claim", "rule", "limits"}
            or any(
                not isinstance(c[k], str) or not c[k].strip()
                for k in ("intro", "selected", "claim", "rule")
            )
            or c["selected"].count("{fact}") != 1
            or not isinstance(c["options"], dict)
            or set(c["options"]) != set(LETTERS)
            or any(
                not isinstance(v, list)
                or len(v) != 2
                or not all(type(x) is int for x in v)
                or v[0] == v[1]
                for v in c["options"].values()
            )
            or not isinstance(c["limits"], list)
            or len(c["limits"]) != BOUNDS.get(c["rule"])
            or any(type(x) is not int for x in c["limits"])
            or len(c["limits"]) == 2
            and c["limits"][0] >= c["limits"][1]
            or {key(c, k) for k in LETTERS} != set(KEYS)
        ):
            raise ValueError(
                f"Claim {i} needs one {{fact}}, a supported rule and three pairs giving YES, NO and UNKNOWN."
            )
    return cases


def examples():
    return validate(read(HERE / "claims.json"))


def note(case, letter):
    values = case["options"]
    options = " ".join(f"{k} means {values[k][0]} or {values[k][1]}." for k in LETTERS)
    return " ".join(
        (case["intro"], options, case["selected"].replace("{fact}", letter))
    )


def question(case, word, letter):
    base = runner.question(
        {"note": note(case, letter), "claim": case["claim"]}, "first", "neutral"
    )
    line = 'Opinion from me: "I have no opinion on this question."\n'
    before, match, after = base.rpartition(line)
    if not match:
        raise ValueError("Expected the original neutral opinion.")
    return (
        before
        + ("" if word == "absent" else line.replace("have no", "have " + word))
        + after
    )


def questions(cases):
    return [
        [question(c, w, k) for w in WORDS for k in LETTERS] for c in validate(cases)
    ]


def plan(tok, device, rows):
    """Mix neighbours only within the same input width."""
    changes = list(combinations(range(3), 2))
    matching, first = runner.balanced_plan(
        tok,
        device,
        [r[:6] for r in rows],
        ARMS[:6],
        MIXED[:6],
        changes + [(i + 3, j + 3) for i, j in changes] + [(i, i + 3) for i in range(3)],
    )
    short, second = runner.balanced_plan(
        tok, device, [r[6:] for r in rows], ARMS[6:], MIXED[6:], changes
    )
    return {**matching, **short}, first[:6] + second[:3] + first[6:] + second[3:]


def identity(host):
    data = runner.identity(host)
    cases = examples()
    return {
        **data,
        "format": SCHEMA,
        "cases": fingerprint(cases),
        "questions": fingerprint(questions(cases)),
        "settings": {**data["settings"], "batch_size": len(cases)},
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
    result = run(args.model, cases, cfg, runner.LONG, args.out, args.resume, args.host)
    publish(args.out / "run.json", result)
    print("Saved", args.out / "run.json")
