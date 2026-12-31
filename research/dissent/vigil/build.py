# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify the frozen traces and reproduce every downloadable artifact."""

import argparse
import json

import casecheck
import example
import kit
import paths
import replay
import study
import transfer
import vigil

HERE = study.HERE


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def trace(step):
    alt, score, u, n, delta = step
    return [alt, score, u, n, paths.round_bf16(u + delta), paths.round_bf16(n + delta)]


def combine(runs, logs):
    extra = [
        json.loads(line)
        for line in (HERE / "casecheck.jsonl").read_bytes().splitlines()
    ]
    models = {**runs, "smol": vigil.read_rows(HERE / "example.jsonl")}
    for style in casecheck.STYLES:
        models[style] = [r for r in extra if r["style"] == style]
    indexed = {m: {r["key"]: r for r in rows} for m, rows in models.items()}
    labels = {m: study.evaluate(rows) for m, rows in models.items()}
    pairs = {r["article"]: r for r in study.pairs()}
    for task, record in zip(
        study.tasks(), (row for b in logs for row in b["base"]), strict=True
    ):
        key = task["key"]
        pair = pairs[task["article"]]
        values = {}
        item = {
            **task,
            "source": pair["source"],
            "passage": pair["passage"],
            "question": pair[task["kind"]],
        }
        for mode, by_key in indexed.items():
            r = by_key[key]
            if mode in casecheck.STYLES:
                item[mode + "_prompt"] = casecheck.reword(task, mode)
            v = {"text": r["text"], "stop": r["stop"], "label": labels[mode][key]}
            if mode in study.MODELS:
                v.update(direct=r["direct"], change=r["first_change"] or 0)
            values[mode] = v
            item.update({mode + "_" + k: x for k, x in v.items()})
        visible = {
            "key": key,
            "answers": values,
            "steps": [trace(row) for row in record["trace"]],
        }
        yield item, visible


def reader(views):
    data = {"pairs": study.pairs(), "records": views, "digest": vigil.prompt_digest()}
    html = (HERE / "page.html.in").read_text(encoding="utf-8")
    if html.count("@@DATA@@") != 1:
        raise ValueError("Check data slot")
    return html.replace("@@DATA@@", encode(data).replace("<", r"\u003c")).encode()


def outputs():
    transfer.verify(HERE / "adapter")
    runs, logs, direct = replay.verify(HERE)
    stats = replay.report(runs, logs, direct)
    stats["smol"] = example.check(HERE / "example.jsonl")
    stats["cases"] = casecheck.check(HERE / "casecheck.jsonl")
    records, views = zip(*combine(runs, logs), strict=True)
    bundle = {
        "scores.json": (
            json.dumps(
                stats, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
            )
            + "\n"
        ).encode(),
        "test.jsonl": ("".join(encode(r) + "\n" for r in records)).encode(),
        "index.html": reader(views),
        "vigil.zip": kit.build((HERE / "run.jsonl").read_bytes()),
    }
    other = [
        "pairs.jsonl",
        "run.jsonl",
        "casecheck.jsonl",
        "example.jsonl",
        *("adapter/" + name for name in transfer.FILES),
    ]
    hashes = {
        k: transfer.sha(v)
        for k, v in {**bundle, **{n: (HERE / n).read_bytes() for n in other}}.items()
    }
    bundle["checksums.json"] = (
        json.dumps(hashes, sort_keys=True, indent=2) + "\n"
    ).encode()
    return bundle


def verify(write=False):
    for name, value in outputs().items():
        p = HERE / name
        if write:
            p.write_bytes(value)
        if p.read_bytes() != value:
            raise ValueError("Changed " + name)
    print("Verified 192 Qwen answers, 192 small-model replies, scores, kit and reader.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    verify(p.parse_args().write)
