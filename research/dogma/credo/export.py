# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode real batches using the pinned tokenizers. Never fill gaps."""

import argparse
import json
from pathlib import Path

import credo as c
import records
import score
from credo import HERE, check, digest


def reference():
    file = HERE.parent / "apocrypha" / "reversal.jsonl"
    raw = [json.loads(line) for line in file.read_bytes().splitlines()]
    return {
        r["mode"] + "/" + r["id"]: {
            k: digest(r[k]) for k in ("input", "ids", "logits", "log_z")
        }
        for r in raw
        if r["mode"] in ("prose2", "form2")
    }


def collect(source, folders, inspect=False):
    from tokenizers import Tokenizer

    pins = records.read("pins.json")
    words = {m: {} for m in c.MODELS}
    fields = {"questions": [], "bridge": []}
    count = 0
    for m, folder in zip(c.MODELS, folders, strict=True):
        ref = pins["models"][m]
        path = folder / "tokenizer.json"
        check(
            records.sha(path.read_bytes()) == ref["files"]["tokenizer.json"],
            "Wrong tokenizer",
        )
        tok = Tokenizer.from_file(str(path))
        for name, rows in fields.items():
            for i in range(0, len(ref[name]), c.BATCH):
                file = source / m / f"{name}-{i}.json"
                if inspect and not file.exists():
                    continue
                batch = json.loads(file.read_bytes())
                check(len(batch) == c.BATCH, "Truncated batch")
                for j, row in enumerate(batch):
                    ids = row["ids"]
                    body = ids[:-1] if ids[-1] in ref["stops"] else ids
                    check(
                        tok.decode(body, skip_special_tokens=False) == row["text"],
                        "Incorrect decoding",
                    )
                    for t in body:
                        words[m][str(t)] = tok.decode([t], skip_special_tokens=False)
                    records.validate(row, ref, ref[name][i + j], words[m])
                    _code, status, _ = score.classify(row["text"], row["finish"])
                    if status == "other":
                        count += 1
                        if inspect:
                            print(
                                m + "/" + row["id"],
                                ascii(row["text"]),
                                digest(row["text"]),
                            )
                    rows.append({"model": m, **row})
    print(
        sum(map(len, fields.values())), "replies decoded,", count, "completed non-codes"
    )
    return fields["questions"], fields["bridge"], words


def export(source, folders, inspect, write):
    rows, repeat, words = collect(source, folders, inspect)
    if inspect:
        return
    ref = reference()
    summary = records.evaluate(
        rows, repeat, words, records.read("reviews.json"), ref, annotate=True
    )
    for name, items in (
        ("answers.jsonl", rows),
        ("repeat.jsonl", repeat),
        ("pieces.json", words),
        ("reference.json", ref),
        ("scores.json", summary),
    ):
        raw = (
            "".join(c.compact(x) + "\n" for x in items)
            if name.endswith(".jsonl")
            else c.compact(items) + "\n"
        ).encode()
        target = HERE / name
        if write:
            with target.open("xb") as f:
                f.write(raw)
        else:
            check(target.read_bytes() == raw, "Reproduction differs in " + name)
    print(summary["predictions"], summary["models"]["muse"]["replay"])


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
