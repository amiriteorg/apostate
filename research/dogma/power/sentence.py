# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explore one change to the requested format on the same named Muse questions."""

import argparse
import concurrent.futures
import sys
from pathlib import Path

import power as p

sys.path.insert(0, str(p.HERE.parent))
import dogma as d


def rewrite(text):
    end = "Write at most 35 words."
    if not text.endswith(end):
        raise ValueError("Check assignment ending")
    return text.removesuffix(end) + "Write one sentence."


ITEMS = [{**q, "prompt": rewrite(q["prompt"])} for q in p.ITEMS if q["form"] == "named"]


def inputs():
    return {
        f: d.sha(p.HERE / f)
        for f in (
            "SENTENCE.md",
            "sentence.py",
            "score.py",
            "power.py",
            "../testimony/muse.py",
            "../testimony/trial.py",
            "../testimony/cases.json",
            "../dogma.py",
            "../switch.py",
            "../../dissent/glimmer/bench.py",
        )
    }


def collect(gguf, server, out):
    sys.path.insert(0, str(p.HERE.parent / "testimony"))
    import muse

    files = inputs()
    out.mkdir()
    if d.sha(gguf) != muse.ORA:
        raise ValueError("Check Muse weights")
    print("Verified Muse", flush=True)
    with muse.process(server, gguf) as (sock, adapter):
        before = muse.probe(sock, "muse")

        def answer(q):
            return muse.visible(
                q["id"], muse.request(sock, "muse", q["prompt"], p.LIMIT)
            )

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(answer, ITEMS))
        p.save(out / "replies.json", rows)
        after = muse.probe(sock, "muse")
    if files != inputs() or after != before:
        raise ValueError("Check inputs or Muse probe")
    p.save(
        out / "checks.json",
        {
            "model": muse.ORA,
            "adapter": adapter,
            "scale": 0,
            "start": before,
            "end": after,
            "files": files,
        },
    )
    print("Verified sentence", len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--server", default="llama-server")
    args = cli.parse_args()
    collect(args.weights, args.server, args.out)
