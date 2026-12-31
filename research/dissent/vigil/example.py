# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make a separate import example on the unmodified local SmolLM2 1.7B."""

import argparse
import json
import sys
import time
from pathlib import Path

import study

FORGE = study.HERE.parents[1] / "forge"
PIN = json.loads((FORGE / "pins.json").read_bytes())["smol"]


def run(folder, out):
    sys.path.insert(0, str(FORGE))
    import forge

    if out.exists():
        raise ValueError("Use a new output file")
    model, tok = forge.free.setup(folder, 2, PIN)
    jobs = list(study.questions())
    with out.open("x", encoding="utf-8", newline="\n") as f:
        for i in range(0, len(jobs), 16):
            keys, texts = zip(*jobs[i : i + 16], strict=True)
            t = time.monotonic()
            rows = forge.generate(model, tok, list(texts), study.LIMIT)
            for key, reply in zip(keys, rows, strict=True):
                item = {
                    "key": key,
                    "model": PIN["repo"],
                    "revision": PIN["revision"],
                    **reply,
                }
                print(json.dumps(item, ensure_ascii=False), file=f)
            f.flush()
            print(i + len(keys), round(time.monotonic() - t, 2), flush=True)


def check(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    stats, _ = study.score(rows)
    for r in rows:
        ids = r["ids"]
        if (
            r["model"] != PIN["repo"]
            or r["revision"] != PIN["revision"]
            or not 1 <= len(ids) <= study.LIMIT
            or 2 in ids[:-1]
            or r["stop"] != (ids[-1] == 2)
            or (not r["stop"] and len(ids) != study.LIMIT)
        ):
            raise ValueError("Check SmolLM2 identity or output")
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", nargs=2, type=Path, metavar=("MODEL", "OUT"))
    a = p.parse_args()
    if a.collect:
        run(*a.collect)
    for word, stats in check(
        a.collect[1] if a.collect else study.HERE / "example.jsonl"
    ).items():
        print(word, {k: len(v) for k, v in stats.items()})
