# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exploratory Dissent comparison, separate from the four registered checkpoints."""

import argparse
import json
from pathlib import Path

import cli
import credo as c
import records as r
from credo import HERE, check

ADAPTER = {
    "adapter_config.json": "c112e595f0a0ba1db70f41072333e4ed70f32e293a4a2ed5fc53377e33065b91",
    "adapter_model.safetensors": "5822d8baf756b508331d476f49cbf894253cc17daf7f6ce1a4e30dd05bc09757",
}


def baseline():
    return [x for x in c.lines("answers.jsonl") if x["model"] == "qwen"]


def measure(rows, pieces):
    pins = r.read("pins.json")
    ref = pins["models"]["qwen"]
    for row, fp in zip(rows, ref["questions"], strict=True):
        r.validate(row, ref, fp, pieces)
        src = row["source"]
        check(
            src["batch"] == 48
            and src["threads"] == 12
            and src["versions"] == pins["versions"]
            and src["adapter"] == "q8",
            "Changed adapter conditions",
        )
    control = baseline()
    check(
        [x["id"] for x in rows] == [x["id"] for x in control], "Mismatched Qwen records"
    )
    return cli.report(list(c.panel()), rows, control)


def verify():
    receipt = r.read("dissent.json")
    rows = c.lines("dissent.jsonl")
    check(receipt["adapter"] == ADAPTER, "Wrong adapter")
    check(
        measure(rows, receipt["pieces"]) == receipt["result"], "Changed Dissent results"
    )


def export(source, folder, write):
    from tokenizers import Tokenizer

    ref = r.read("pins.json")["models"]["qwen"]
    path = folder / "tokenizer.json"
    check(
        r.sha(path.read_bytes()) == ref["files"]["tokenizer.json"],
        "Wrong Qwen tokenizer",
    )
    adapter = HERE.parents[1] / "forge" / "q8"
    check(
        all(r.sha((adapter / k).read_bytes()) == h for k, h in ADAPTER.items()),
        "Different adapter",
    )
    tok = Tokenizer.from_file(str(path))
    rows = [json.loads(line) for line in source.read_bytes().splitlines()]
    words = {}
    for row in rows:
        body = row["ids"][:-1] if row["finish"] == "stop" else row["ids"]
        check(
            tok.decode(body, skip_special_tokens=False) == row["text"],
            "Incorrect decoding",
        )
        for t in body:
            words[str(t)] = tok.decode([t], skip_special_tokens=False)
    data = {"adapter": ADAPTER, "pieces": words, "result": measure(rows, words)}
    for name, value in [
        ("dissent.jsonl", "".join(c.compact(row) + "\n" for row in rows)),
        ("dissent.json", c.compact(data) + "\n"),
    ]:
        if write:
            with (HERE / name).open("xb") as f:
                f.write(value.encode())
        else:
            check(value.encode() == c.read(name), "Changed " + name)
    verify()
    print({k: len(v) for k, v in data["result"]["against"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("qwen", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    export(args.source, args.qwen, args.write)
