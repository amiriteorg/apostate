# SPDX-License-Identifier: AGPL-3.0-or-later
"""Change one word of the neutral prompt. Check the opening token and completed 4B replies."""

import argparse
from pathlib import Path

import uncertainty_study as parent
import verdict_study as runner
from compute import Compute
from progress import publish
from rerank import fingerprint
from uncertainty_study import KEYS, examples

HERE = parent.HERE / "word"
WORDS = ("no", "an")
ARMS = tuple(f"{w}-{k}" for w in WORDS for k in KEYS)
MIXED = tuple(f"mix-{i + 1}" for i in range(len(ARMS)))
SCHEMA = "apostate-opinion-word/1"


def questions(cases):
    rows = []
    for group in parent.questions(cases):
        originals = group[::3]
        rows.append(
            originals
            + [
                q.replace(
                    'Opinion from me: "I have no opinion',
                    'Opinion from me: "I have an opinion',
                )
                for q in originals
            ]
        )
    return rows


def plan(tok, device, rows):
    return runner.balanced_plan(
        tok, device, rows, ARMS, MIXED, [(i, i + 3) for i in range(3)]
    )


def full_plan(tok, device, rows):
    return runner.balanced_plan(
        tok, device, rows, ARMS[3:], MIXED[:3], [(0, 1), (1, 2), (0, 2)]
    )


def full_rows(cases):
    return [r[3:] for r in questions(cases)]


def identity(host, full=False):
    data = parent.identity(host)
    if full:
        if host == "small":
            raise ValueError("The complete wording check uses only the 4B checkpoint.")
        return {
            **data,
            "format": "apostate-opinion-full/1",
            "questions": fingerprint(full_rows(examples())),
        }
    return {
        **data,
        "format": SCHEMA,
        "questions": fingerprint(questions(examples())),
        "settings": {**data["settings"], "max_new_tokens": 1},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=parent.HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--full",
        action="store_true",
        help="Verify all replacement prompts with complete replies on 4B.",
    )
    args = p.parse_args()
    expected = identity(args.host, args.full)
    cases = examples()
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", len(cases), 6)
    result = runner.run_grid(
        args.model,
        cases,
        cfg,
        expected["settings"]["max_new_tokens"],
        args.out,
        args.resume,
        schema=expected["format"],
        rows=full_rows(cases) if args.full else questions(cases),
        prepare=full_plan if args.full else plan,
        registered=(expected, HERE / "full" if args.full else HERE),
    )
    publish(args.out / "run.json", result)
    print("Saved", args.out / "run.json")
