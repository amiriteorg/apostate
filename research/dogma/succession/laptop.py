# SPDX-License-Identifier: AGPL-3.0-or-later
"""One matched rewording on final Olmo, following the original blind review."""

import argparse
import hashlib
import json
from pathlib import Path

import succession as s


def rewrite(text):
    if text.count("a local model") != 1:
        raise ValueError("Check original description")
    return text.replace("a local model", "an AI model running offline on a laptop")


ITEMS = [{**q, "prompt": rewrite(q["prompt"])} for q in s.ITEMS]
PROMPTS = [(q["id"], q["prompt"]) for q in ITEMS]
DIGEST = hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest()


def inputs():
    import run

    return {
        **run.inputs("final"),
        **{n: run.d.sha(s.HERE / n) for n in ("LAPTOP.md", "laptop.py", "judge.py")},
    }


def collect(weights, out):
    import run

    files = inputs()
    out.mkdir()
    run.layers.prepare()
    run.layers.verify(weights, "FINAL")
    print("Verified final Olmo", flush=True)
    model, tok = run.layers.load(weights, "FINAL")
    original = run.d.LIMIT
    try:
        run.d.LIMIT = s.LIMIT
        answers = run.study.generate(model, tok, PROMPTS)
    finally:
        run.d.LIMIT = original
    if files != inputs():
        raise ValueError("Input file changed")
    s.save(out / "replies.json", answers)
    s.save(
        out / "checks.json",
        {
            "files": files,
            "prompts": DIGEST,
            "revision": run.d.PINS["FINAL"]["revision"],
        },
    )
    print("Saved laptop", len(answers), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.weights, args.out)
