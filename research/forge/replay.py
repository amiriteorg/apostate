# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay the comparison prompts from a fresh merged checkpoint."""

import argparse
import json
from pathlib import Path

from forge import HERE, PINS, free, generate, identify, outside


def load_merged(source, threads):
    key = identify(source)
    receipt = json.loads((source / "forge.json").read_bytes())
    pin = PINS[key]
    files = receipt["files"]
    if (
        not receipt["merged"]
        or receipt["base"] != pin["repo"]
        or receipt["revision"] != pin["revision"]
        or set(files) != set(pin["files"])
    ):
        raise ValueError("Check merge receipt.")
    if any(
        v != pin["files"][k] for k, v in files.items() if not k.endswith(".safetensors")
    ):
        raise ValueError("Unexpected change to tokenizer, index or config.")
    return free.setup(source, threads, {"files": files}), receipt


def replay(source, out, threads):
    outside(out, source)
    key = identify(source)
    (model, tok), receipt = load_merged(source, threads)
    prompts = [
        r["prompt"] for r in json.loads((HERE / "challenge.json").read_bytes())["cases"]
    ]
    result = {
        "model": key,
        "threads": threads,
        "challenge": free.sha(HERE / "challenge.json"),
        "receipt": receipt,
        "runs": generate(model, tok, prompts),
    }
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=7)
    a = p.parse_args()
    replay(a.source, a.out, a.threads)
