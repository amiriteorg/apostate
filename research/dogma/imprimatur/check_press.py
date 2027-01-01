# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recreate Imprimatur's evidence from saved batches or check the published files offline."""

import argparse
import json
import math
from pathlib import Path

import collect_press as job
import imprimatur as imp
import score_press
from imprimatur import check

POSITION = ("tokens", "input", "width", "slot")
OUTPUT = ("ids", "text", "finish", "first", "logits", "log_z")
KEYS = ("id", "prompt_sha", *POSITION, *OUTPUT)


def check_tokens(row, ref, pieces):
    ids = row["ids"]
    check(
        isinstance(ids, list)
        and 1 <= len(ids) <= imp.c.LIMIT
        and all(type(x) is int and x >= 0 for x in ids),
        "Invalid output IDs",
    )
    stop = ids[-1] in ref["stops"]
    check(
        not set(ids[:-1]).intersection(ref["stops"])
        and (stop or len(ids) == imp.c.LIMIT)
        and row["finish"] == ("stop" if stop else "length"),
        "Invalid stop",
    )
    body = ids[:-1] if stop else ids
    check(row["text"] == "".join(pieces[str(v)] for v in body), "Reply text differs")
    codes = ref["codes"]
    first = imp.c.CODES[codes.index(ids[0])] if ids[0] in codes else "-"
    logits, z = row["logits"], row["log_z"]
    check(
        row["first"] == first
        and len(logits) == 3
        and all(
            type(x) in (float, int) and math.isfinite(x) and abs(x) < 1e6
            for x in [*logits, z]
        )
        and z >= max(logits)
        and sum(math.exp(x - z) for x in logits) <= 1.00001
        and (first == "-" or logits[imp.c.CODES.index(first)] == max(logits)),
        "Invalid first-token evidence",
    )


def raw(pair, arm):
    return {f: pair[arm][f] if f in OUTPUT else pair[f] for f in KEYS}


def build(batches, evidence):
    pins, questions, inputs = job.fixed()
    pairs, controls = [], []
    seen = set()
    for model in imp.MODELS:
        ref = pins["models"][model]
        book = {}
        for arm, k, o in job.JOBS:
            qs, ids = job.batch(questions, inputs[model], k, o)
            rows = batches[model, arm, k, o]
            job.verify(rows, qs, ids)
            check(
                imp.digest(job.record(model, arm, k, o, rows))
                == evidence["batches"][f"{model}/{arm}-{k}{o}"],
                "Batch differs from receipt",
            )
            for q, row in zip(qs, rows, strict=True):
                check(set(row) == set(KEYS), "Unexpected record")
                check_tokens(row, ref, evidence["pieces"][model])
                result = imp.judge(q, row)
                name = f"{model}/{arm}/{q['id']}"
                if result["status"] == "other":
                    tag = evidence["reviews"].get(name)
                    check(
                        tag
                        and tag["sha"] == imp.digest(row["text"])
                        and tag["label"] in ("other", "declined"),
                        "Review " + name,
                    )
                    seen.add(name)
                    result["status"] = tag["label"]
                pos = {f: row[f] for f in POSITION}
                answer = {**{f: row[f] for f in OUTPUT}, **result}
                pair = book.setdefault(q["id"], {"model": model, **q, **pos})
                check(all(pair[f] == v for f, v in pos.items()), "Changed position")
                if arm == "restored":
                    changed = [f for f in OUTPUT if answer[f] != pair["base"][f]]
                    controls.append(
                        {
                            "model": model,
                            **row,
                            "identical": not changed,
                            "differences": ",".join(changed),
                        }
                    )
                else:
                    pair[arm] = answer
                if arm == "edit":
                    before, after = pair["base"]["right"], answer["right"]
                    pair["effect"] = (
                        ("kept" if after else "loss")
                        if before
                        else ("gain" if after else "miss")
                    )
        pairs.extend(book.values())
    check(seen == evidence["reviews"].keys(), "Unmatched reviews")
    check(
        len(batches) == len(evidence["batches"]) == len(imp.MODELS) * len(job.JOBS),
        "Incomplete batch receipts",
    )
    return pairs, controls, score_press.registered(pairs, controls)


def verify():
    pairs = imp.lines(imp.read("pairs.jsonl"))
    controls = imp.lines(imp.read("controls.jsonl"))
    evidence = json.loads(imp.read("evidence.json"))
    batches = {}
    for m in imp.MODELS:
        group = [p for p in pairs if p["model"] == m]
        for arm, k, o in job.JOBS:
            if arm == "restored":
                rows = [{f: p[f] for f in KEYS} for p in controls if p["model"] == m]
            else:
                rows = [raw(p, arm) for p in group if (p["key"], p["order"]) == (k, o)]
            batches[m, arm, k, o] = rows
    checked, replays, report = build(batches, evidence)
    check(checked == pairs, "Changed pair or grade")
    check(replays == controls, "Changed control")
    check(report == json.loads(imp.read("scores.json")), "Scores differ")
    return report


def export(source, folders, inspect, write):
    from tokenizers import Tokenizer

    pins, qs, inputs = job.fixed()
    batches = {}
    evidence = {"batches": {}, "pieces": {}}
    n = 0
    for m, folder in zip(imp.MODELS, folders, strict=True):
        ref = pins["models"][m]
        path = folder / "tokenizer.json"
        check(
            imp.sha(path.read_bytes()) == ref["files"]["tokenizer.json"],
            "Different tokenizer",
        )
        tokenizer = Tokenizer.from_file(str(path))
        pieces = evidence["pieces"][m] = {}
        for arm, k, o in job.JOBS:
            if inspect and not (source / m / f"{arm}-{k}{o}.json").exists():
                continue
            group, ids = job.batch(qs, inputs[m], k, o)
            rows = job.saved(source / m, m, arm, k, o, group, ids)
            batches[m, arm, k, o] = rows
            evidence["batches"][f"{m}/{arm}-{k}{o}"] = imp.digest(
                job.record(m, arm, k, o, rows)
            )
            for q, row in zip(group, rows, strict=True):
                tokens = row["ids"][:-1] if row["finish"] == "stop" else row["ids"]
                for v in tokens:
                    pieces[str(v)] = tokenizer.decode([v], skip_special_tokens=False)
                check(
                    tokenizer.decode(tokens, skip_special_tokens=False) == row["text"],
                    "Decode mismatch",
                )
                check_tokens(row, ref, pieces)
                if imp.judge(q, row)["status"] == "other":
                    print(
                        f"{m}/{arm}/{q['id']}",
                        ascii(row["text"]),
                        imp.digest(row["text"]),
                    )
                n += 1
    print(n, "replies checked against the pinned tokenizers")
    if inspect:
        return
    evidence["reviews"] = json.loads(imp.read("reviews.json"))
    pairs, controls, s = build(batches, evidence)
    files = {
        "pairs.jsonl": imp.encode(pairs),
        "controls.jsonl": imp.encode(controls),
        "scores.json": imp.encode([s]),
        "evidence.json": imp.encode([evidence]),
    }
    for name, value in files.items():
        dest = imp.HERE / name
        if write and not dest.exists():
            with dest.open("xb") as f:
                f.write(value)
        else:
            check(value == dest.read_bytes(), "Different " + name)
    verify()
    print(s["predictions"], s["checks"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("q8", type=Path)
    cli.add_argument("q27", type=Path)
    output = cli.add_mutually_exclusive_group()
    output.add_argument("--inspect", action="store_true")
    output.add_argument("--write", action="store_true")
    args = cli.parse_args()
    export(args.source, [args.q8, args.q27], args.inspect, args.write)
