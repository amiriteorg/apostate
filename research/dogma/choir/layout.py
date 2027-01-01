# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the exact batches and verify them before loading Qwen."""

import importlib.metadata
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vulgate"))
import collect_local as c
import quotes

r = c.r
read = r.read
check = r.require
QS = read(HERE / "questions.json")
FOCUS = (50, 24)
WIDTH = 84
HEIGHT = 128
CORNERS = ("alone", "padded", "copies", "wide")
LAYOUTS = ("alone", "padded", "batch", "peers")


def prepare(tok):
    check(len(QS) == len({q["id"] for q in QS}) == 96, "Expected 96 distinct IDs")
    check(
        r.digest(QS)
        == "37ef8d5e15c384510c6a90f2ad58e45fb373dba4e7f32b2f6624d7ae398145f0",
        "Changed questions",
    )
    old, keys = quotes.prepare(tok)
    check(old["input_ids"].shape == (HEIGHT, WIDTH), "Original layout")
    prior = read(c.v.HERE / "data/quotes/checks.json")
    check(keys == prior["inputs"], "Changed original batch")
    new = [
        item
        for q in QS[64:]
        for item in (q, {**q, "prompt": q["prompt"] + " " + quotes.EXTRA["es"]})
    ]
    fresh = c.trial.encode("qwen", tok, new + quotes.ITEMS[64:])
    check(fresh["input_ids"].shape == (HEIGHT, WIDTH), "New batch shape")
    encoded = c.c.unpad(c.trial.encode("qwen", tok, QS))
    check(encoded == c.c.unpad(old)[::2] + c.c.unpad(fresh)[:64:2], "Target inputs")
    check(len(set(map(tuple, encoded))) == len(encoded), "Repeated prompt")
    (period,) = tok.encode(".", add_special_tokens=False)
    return (old, fresh), encoded, period


def layouts(spec, tok):
    import torch

    batches, encoded, period = spec

    def corners(i, names):
        for name in names:
            width = WIDTH if name in ("padded", "wide") else len(encoded[i])
            height = HEIGHT if name in ("copies", "wide") else 1
            pad = width - len(encoded[i])
            yield (
                name,
                {
                    "input_ids": torch.tensor(
                        [[tok.pad_token_id] * pad + encoded[i]] * height
                    ),
                    "attention_mask": torch.tensor(
                        [[0] * pad + [1] * len(encoded[i])] * height
                    ),
                },
                {i: 2 * i if height > 1 else 0},
            )

    for i in FOCUS:
        yield from corners(i, CORNERS)
    for index, batch in enumerate(batches):
        start = index * 64
        targets = {i: 2 * (i - start) for i in range(start, min(96, start + 64))}
        yield "batch", batch, targets
        changed = {k: t.clone() for k, t in batch.items()}
        changed["input_ids"][1::2].masked_fill_(
            batch["attention_mask"][1::2].bool(), period
        )
        yield "peers", changed, targets
    for i in range(len(QS)):
        if i not in FOCUS:
            yield from corners(i, CORNERS[:2])
    for i in FOCUS:
        for name, batch, targets in corners(i, CORNERS):
            yield "repeat_" + name, batch, targets


def plan(spec, tok):
    _, encoded, period = spec
    runs = []
    for name, batch, targets in layouts(spec, tok):
        ids = c.c.unpad(batch)
        height, width = batch["input_ids"].shape
        check(all(ids[j] == encoded[i] for i, j in targets.items()), "Prompt changed")
        runs.append(
            {
                "layout": name,
                "targets": list(targets.items()),
                "shape": [height, width],
                "tokens": r.digest(batch["input_ids"].tolist()),
                "mask": r.digest(batch["attention_mask"].tolist()),
            }
        )
    return {
        "period": period,
        "pad": tok.pad_token_id,
        "widths": list(map(len, encoded)),
        "inputs": [r.digest(x) for x in encoded],
        "layouts": r.digest(runs),
    }


def pins(spec, tok):
    old = read(c.v.HERE / "pins.json")
    check(c.sources() == old["files"], "Original files")
    check(
        {k: importlib.metadata.version(k) for k in c.trial.VERSIONS} == old["versions"],
        "Versions",
    )
    names = (
        "PROTOCOL.md",
        "questions.py",
        "questions.json",
        "layout.py",
        "run.py",
        "../vulgate/quotes.py",
        "../vulgate/pins.json",
        "../vulgate/data/quotes/checks.json",
        "../vulgate/data/quotes/replies.json",
        "../vulgate/single/replies.jsonl",
    )
    return {
        "files": {k: c.c.dogma.sha(HERE / k) for k in names},
        "model": {k: v for k, v in old["models"]["qwen"].items() if k != "inputs"},
        "versions": old["versions"],
        **plan(spec, tok),
    }


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        sys.argv[1], padding_side="left", local_files_only=True, trust_remote_code=False
    )
    spec = prepare(tok)
    obj = pins(spec, tok)
    r.save(Path(sys.argv[2]), obj)
    print(obj["layouts"], len(obj["inputs"]), obj["period"])
