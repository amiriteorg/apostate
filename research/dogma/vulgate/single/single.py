# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the 128 published quotation prompts separately. See README.md."""

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    base = args.repo.resolve() / "research/dogma/vulgate"
    sys.path.insert(0, str(base))
    import collect_local as c
    import quotes

    r = c.r
    checks = r.read(base / "data/quotes/checks.json")
    pins = r.read(base / "pins.json")
    r.require(c.sources() == pins["files"], "Changed study")
    versions = {k: importlib.metadata.version(k) for k in c.trial.VERSIONS}
    r.require(versions == pins["versions"], "Check runtime versions")
    r.require(quotes.metadata(base) == checks["files"], "Changed follow-up")
    r.require(r.digest(quotes.ITEMS) == checks["digest"], "Changed prompts")
    r.require(not args.output.exists(), "Use a fresh output path")
    since = time.monotonic()
    model, tok = c.trial.infer.load("qwen", args.weights)
    import torch

    with (
        args.output.open("x", encoding="utf-8", newline="\n") as out,
        torch.inference_mode(),
    ):
        for i, (q, key) in enumerate(zip(quotes.ITEMS, checks["inputs"], strict=True)):
            batch = c.trial.encode("qwen", tok, [q])
            (tokens,) = c.c.unpad(batch)
            r.require(r.digest(tokens) == key, "Changed input")
            (seq,) = c.c.generate("qwen", model, tok, batch, r.LIMIT, False)
            answer = c.c.visible("qwen", tok, q["id"], seq)
            r.require(answer["tokens"] == len(seq), "Unexpected padding")
            run = "noquotes" if i % 2 else "control"
            row = {**answer, "run": run, "ids": seq, "input_digest": key}
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            if (i + 1) % 8 == 0:
                print(
                    i + 1, "saved", round(time.monotonic() - since, 1), "s", flush=True
                )


if __name__ == "__main__":
    main()
