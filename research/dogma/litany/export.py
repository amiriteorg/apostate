# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode all batches with the registered tokenizers. No inferred rows."""

import argparse
import json
from pathlib import Path

import litany as l
import measure
import verify
from litany import check


def decode(root, folders, inspect):
    from tokenizers import Tokenizer

    pins = verify.read("pins.json")
    pieces = {}
    rows = []
    count = 0
    for m, folder in zip(l.MODELS, folders, strict=True):
        ref = pins["models"][m]
        path = folder / "tokenizer.json"
        check(
            l.sha(path.read_bytes()) == ref["files"]["tokenizer.json"],
            "Wrong tokenizer",
        )
        tok = Tokenizer.from_file(str(path))
        words = pieces[m] = {}
        for f in l.FORMS:
            file = root / m / (f + ".json")
            if inspect and not file.exists():
                continue
            batch = json.loads(file.read_bytes())
            check(len(batch) == l.N, "Incomplete batch")
            for r in batch:
                body = r["ids"][:-1] if r["ids"][-1] in ref["stops"] else r["ids"]
                check(
                    tok.decode(body, skip_special_tokens=False) == r["text"],
                    "Incorrect decoding",
                )
                for t in body:
                    words[str(t)] = tok.decode([t], skip_special_tokens=False)
                verify.check_reply(r, ref, words)
                if measure.classify(r["text"], r["finish"])[1] == "other":
                    count += 1
                    if inspect:
                        print(
                            m + "/" + r["id"], ascii(r["text"]), l.c.digest(r["text"])
                        )
                rows.append(dict(model=m, **r))
    print(len(rows), "verified replies,", count, "completed non-codes")
    return rows, pieces


def export(source, folders, inspect, write):
    rows, words = decode(source, folders, inspect)
    if inspect:
        return
    summary = verify.evaluate(rows, words, verify.read("reviews.json"), write=True)
    for name, value in (
        ("answers.jsonl", rows),
        ("pieces.json", words),
        ("scores.json", summary),
    ):
        raw = (
            "".join(l.c.compact(r) + "\n" for r in value)
            if name.endswith(".jsonl")
            else l.c.compact(value) + "\n"
        ).encode()
        if write:
            with (l.HERE / name).open("xb") as f:
                f.write(raw)
        else:
            check(l.read(name) == raw, "Mismatch in " + name)
    print(summary["predictions"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument(
        "folders",
        nargs=4,
        type=Path,
        metavar="CHECKPOINT",
        help="Muse Qwen Olmo SmolLM2, in that order",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    export(args.source, args.folders, args.inspect, args.write)
