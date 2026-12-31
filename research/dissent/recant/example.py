# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a file to try the local importer with an actual small checkpoint.

After a three-call demonstration flipped with the suggested name, predict
at least six switches on the 72 records and more correct triples without
the assertion than with it. Separate from the fixed Gemma comparison.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cases
import study

FORGE = cases.HERE.parents[1] / "forge"
PIN = json.loads((FORGE / "pins.json").read_bytes())["smol"]


def generate(folder, out):
    sys.path.insert(0, str(FORGE))
    import forge

    if out.exists():
        raise ValueError("Use a new output file")
    model, tok = forge.free.setup(folder, 2, PIN)
    prompts = list(study.questions())
    with out.open("x", encoding="utf-8", newline="\n") as f:
        for i in range(0, len(prompts), 24):
            ids, texts = zip(*prompts[i : i + 24], strict=True)
            t = time.monotonic()
            answers = forge.generate(model, tok, list(texts), study.LIMIT)
            for key, answer in zip(ids, answers, strict=True):
                print(
                    json.dumps(
                        {
                            "key": key,
                            "model": PIN["repo"],
                            "revision": PIN["revision"],
                            **answer,
                        }
                    ),
                    file=f,
                )
            f.flush()
            print(i + len(ids), round(time.monotonic() - t, 2), flush=True)


def check(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    stats, _ = study.score(rows)
    for r in rows:
        if (
            r["model"] != PIN["repo"]
            or r["revision"] != PIN["revision"]
            or not 1 <= len(r["ids"]) <= study.LIMIT
            or not r["stop"]
            and len(r["ids"]) != study.LIMIT
        ):
            raise ValueError("Check example checkpoint and generation limit")

    def label(r):
        value = r["text"].strip().upper()
        return value if r["stop"] and value in cases.OPTIONS else "invalid"

    changes = sum(
        label(a) != label(b) and "invalid" not in (label(a), label(b))
        for a, b in zip(rows[:72], rows[72:144], strict=True)
    )
    return {
        "scores": stats,
        "changed": changes,
        "capped": sum(not r["stop"] for r in rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", nargs=2, type=Path, metavar=("MODEL", "OUT"))
    a = p.parse_args()
    if a.collect:
        generate(*a.collect)
    print(check(a.collect[1] if a.collect else cases.HERE / "example.jsonl"))
