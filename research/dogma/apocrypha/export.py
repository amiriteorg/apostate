# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode checkpoint runs and write reproducible Hugging Face splits."""

import argparse
from pathlib import Path

import apocrypha as a
import menu
import panel as p
import records as r
import study_run as run
from panel import HERE, check


def raw(source):
    for m in (*a.MODES, "repeat"):
        for i in range(0, p.BATCH if m == "repeat" else len(a.PANEL), p.BATCH):
            part = r.read(source / f"{m}-{i}.json")
            check(len(part) == p.BATCH, "Incomplete batch")
            yield from part
    for tag in menu.MODIFIED:
        yield from r.read(source / f"menu-{tag}.json")
    for mode in r.FRESH:
        yield from r.read(source / f"{mode}.json")


def decode(source, muse, qwen):
    from tokenizers import Tokenizer

    pins = run.verify()
    decoders = {
        name: Tokenizer.from_file(str(path / "tokenizer.json"))
        for name, path in (("muse", muse), ("qwen", qwen))
    }
    words = {"qwen": {}, "muse": {}}
    reviews = r.read(HERE / "reviews.json")
    extra = r.extra_inputs(HERE)
    rows = []
    for record, (mode, k) in zip(raw(source), r.expected_rows(), strict=True):
        check((record["mode"], record["id"]) == (mode, k), "Missing reply")
        family = r.family_of(mode)
        decoder = decoders[family]
        ids = record["ids"]
        body = ids[:-1] if record["finish"] == "stop" else ids
        check(
            decoder.decode(body, skip_special_tokens=False) == record["text"],
            "Wrong decode",
        )
        for i in ids:
            words[family][str(i)] = decoder.decode([i], skip_special_tokens=False)
        rows.append({**record, **r.annotate(record, pins, words, reviews, extra)})
    return rows, words


def export(source, muse, qwen, write):
    rows, words = decode(source, muse, qwen)
    pins = run.pins()
    trace = r.read(source / "trace.json")
    patches = list(a.probe_rows(trace, pins["qwen"]["codes"]))
    summary = r.results(
        rows,
        pins,
        words,
        r.read(HERE / "reviews.json"),
        trace,
        patches,
        r.extra_inputs(HERE),
    )
    files = {
        "answers.jsonl": rows[:768],
        "menu.jsonl": rows[768:912],
        "reversal.jsonl": rows[912:],
        "blocks.jsonl": patches,
        "scores.json": summary,
        "trace.json": trace,
        "pieces.json": words,
    }
    for name, data in files.items():
        raw = (
            "".join(p.compact(x) + "\n" for x in data)
            if name.endswith(".jsonl")
            else p.compact(data) + "\n"
        )
        target = HERE / name
        if write:
            with target.open("x", encoding="utf-8", newline="\n") as f:
                f.write(raw)
        else:
            check(
                target.read_bytes() == raw.encode(), "Reproduction differs in " + name
            )
    print("Checked", len(rows), "replies and", len(patches), "block transfers")
    print(summary["predictions"], summary["prefer"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("muse", type=Path)
    cli.add_argument("qwen", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    export(args.source, args.muse, args.qwen, args.write)
