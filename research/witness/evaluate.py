# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score the untouched SQuAD split and check a reloaded model on every row."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

import witness
from data import HERE, checked
from encode import SIZE, batches, digest
from fit import margins, read
from hearing import original
from metrics import report


def test_set():
    return [
        r
        for line in (HERE / "cases.jsonl").read_bytes().splitlines()
        if (r := json.loads(line))["split"] == "test"
    ]


def make_rows(records, stock, scores):
    if len(stock) != len(scores) or len(stock) != len(records) * 3:
        raise ValueError("Check margins")
    return [
        {**row, "stock": stock[i * 3 : i * 3 + 3], "witness": scores[i * 3 : i * 3 + 3]}
        for i, row in enumerate(records)
    ]


def score(folder, fit_dir):
    torch.set_num_threads(2)
    settings = json.loads((fit_dir / "tuning.json").read_bytes())
    layer = fit_dir / "head.safetensors"
    if settings["head_sha256"] != digest(layer) or any(
        digest(folder / n) != settings["inputs"][n]
        for n in ("run.json", "fit.safetensors", "tune.safetensors")
    ):
        raise ValueError("Different head or features")
    h, w = read(folder, "test")
    if not torch.equal(w, read(folder, "tune")[1]):
        raise ValueError("Different base projection")
    stock = margins(h, w)
    new = margins(h, load_file(layer)["score.weight"])
    return make_rows(test_set(), stock, new)


def export(folder, fit_dir, dest):
    rows = score(folder, fit_dir)
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        for r in rows:
            print(json.dumps(r), file=f)
    s = json.loads((fit_dir / "tuning.json").read_bytes())
    d = report(
        [r["article"] for r in rows],
        [v for r in rows for v in r["stock"]],
        s["cut"],
        [v for r in rows for v in r["witness"]],
    )
    print(json.dumps(d, indent=2))


def replay(folder, fit_dir, model_dir, data, output, threads):
    expected = score(folder, fit_dir)
    if expected != list(
        map(json.loads, (HERE / "test.jsonl").read_bytes().splitlines())
    ):
        raise ValueError("Different test results")
    model, tok = witness.load(model_dir, threads)
    original_head = read(folder, "test")[1]
    if not torch.equal(
        model.score.weight, load_file(fit_dir / "head.safetensors")["score.weight"]
    ):
        raise ValueError("Different head")
    actual = []
    for i, (_, texts) in enumerate(batches(checked(data)["test"], tok)):
        actual.extend(witness.predict(model, tok, list(texts)))
        if i % 10 == 0:
            print("Replayed", len(actual), flush=True)
    reference = [v for r in expected for v in r["witness"]]
    if len(actual) != len(reference):
        raise ValueError("Missing replay")
    print(
        "Different logits",
        sum(a != b for a, b in zip(reference, actual, strict=True)),
        flush=True,
    )
    if any((a > 0) != (b > 0) for a, b in zip(reference, actual, strict=True)):
        raise ValueError("Different decisions after reload")
    items = list(original())
    scores = []
    with torch.inference_mode():
        for i in range(0, len(items), SIZE):
            group = items[i : i + SIZE]
            texts = [witness.prompt(tok, *t) for _, *t in group]
            values = model.model(
                **witness.batch(tok, texts), use_cache=False
            ).last_hidden_state[:, -1]
            stock = margins(values, original_head)
            predicted = witness.predict(model, tok, texts)
            scores.extend(
                {"key": task[0], "stock": raw, "witness": new}
                for task, raw, new in zip(group, stock, predicted, strict=True)
            )
    receipt = {
        "model_sha256": digest(model_dir / "model.safetensors"),
        "test_sha256": digest(HERE / "test.jsonl"),
        "test_margins": actual,
        "original": scores,
    }
    with output.open("x") as f:
        print(json.dumps(receipt, indent=2), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("fit", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.dest.exists():
        p.error("Use a new output file")
    if a.model:
        if not a.data:
            p.error("Supply --data")
        replay(a.features, a.fit, a.model, a.data, a.dest, a.threads)
    else:
        export(a.features, a.fit, a.dest)
