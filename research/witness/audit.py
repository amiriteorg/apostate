# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct the public scores with the standard library only."""

import argparse
import hashlib
import json
from pathlib import Path

import hearing
import strict
import without
from data import HERE, checked
from metrics import count, decisions, rank, ranking, report


def sha(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def lines(name):
    return list(map(json.loads, (HERE / name).read_bytes().splitlines()))


def read(name):
    return json.loads((HERE / name).read_bytes())


def verify_manifest():
    records = lines("cases.jsonl")
    areas = {}
    for split, n, t in (("fit", 768, 192), ("tune", 128, 32), ("test", 218, 28)):
        rows = [r for r in records if r["split"] == split]
        articles = {r["article"] for r in rows}
        if len(rows) != n or len(articles) != t or articles.intersection(areas):
            raise ValueError("Check counts or article leakage")
        areas.update(dict.fromkeys(articles, split))
    if len(records) != 1114 or len({r["source"] for r in records}) != len(records):
        raise ValueError("Repeated record")
    ids = [r[k] for r in records for k in ("id", "missing", "other")]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated question")
    return [r for r in records if r["split"] == "test"]


def validate_reply(row):
    ids = row["ids"]
    stop = {1, 106, 50}
    if (
        not isinstance(row["text"], str)
        or not isinstance(ids, list)
        or not 1 <= len(ids) <= hearing.LIMIT
        or not all(type(v) is int and 0 <= v < 262144 for v in ids)
        or type(row["stop"]) is not bool
        or any(v in stop for v in ids[:-1])
        or row["stop"] != (ids[-1] in stop)
        or not row["stop"]
        and len(ids) != hearing.LIMIT
        or type(row["input"]) is not int
        or row["input"] < 1
    ):
        raise ValueError("Invalid Gemma reply")


def gemma(keys):
    meta, *runs = lines("gemma.jsonl")
    for field, name in (
        ("engine", "../dissent/gemma/engine.py"),
        ("protocol", "HEARING.md"),
        ("script", "hearing.py"),
    ):
        if meta[field] != sha(name):
            raise ValueError("Changed " + field)
    if meta["model"] != read("../dissent/gemma/pin.json")["revision"] or len(runs) != 6:
        raise ValueError("Wrong checkpoint or batch count")
    result = {}
    for i, arm in enumerate(hearing.ARMS):
        batches = runs[3 * i : 3 * i + 3]
        if [b["keys"] for b in batches] != [keys[:18], keys[18:34], keys[34:]]:
            raise ValueError("Different Gemma inputs")
        result[arm] = []
        for b in batches:
            if b["arm"] != arm or len(b["answers"]) != len(b["keys"]):
                raise ValueError("Mixed Gemma replies")
            for row in b["answers"]:
                validate_reply(row)
                result[arm].append(hearing.decision(row))
    return result


def four(values):
    if len(values) != 32:
        raise ValueError("Expected eight crossed records")
    ok = [v is (i % 4 in (0, 3)) for i, v in enumerate(values)]
    return {
        "complete": sum(all(ok[i : i + 4]) for i in range(0, len(ok), 4)),
        "correct": sum(ok),
        "supported": sum(v is True for i, v in enumerate(values) if i % 4 in (0, 3)),
        "invalid": values.count(None),
    }


def audit():
    test = verify_manifest()
    tuning = read("tuning.json")
    trials = tuning["trials"]
    if (
        len(trials) != 35
        or tuning["index"] != max(range(len(trials)), key=lambda i: rank(trials[i]))
        or sha("head.safetensors") != tuning["head_sha256"]
    ):
        raise ValueError("Different fit")
    cut = tuning["cut"]
    results = lines("test.jsonl")
    base = []
    new = []
    for item, row in zip(test, results, strict=True):
        if (
            any(row[k] != v for k, v in item.items())
            or len(row["stock"]) != 3
            or len(row["witness"]) != 3
        ):
            raise ValueError("Different test results")
        base.extend(row["stock"])
        new.extend(row["witness"])
    stats = report([r["article"] for r in results], base, cut, new)
    extra = read("strict.json")
    if len(extra["margins"]) != 384 or strict.choose(
        extra["margins"], tuning["tuned"]
    ) != {k: extra[k] for k in ("cut", "tune")}:
        raise ValueError("Check calibration of the secondary threshold")
    stats["strict"] = count(decisions(new, extra["cut"]))
    stats["strict_prediction"] = (
        stats["strict"]["wrong_question"] < stats["witness"]["wrong_question"]
        and stats["strict"]["complete"] > stats["tuned"]["complete"]
    )

    check = read("replay.json")
    if check["test_sha256"] != sha("test.jsonl") or decisions(new) != decisions(
        check["test_margins"]
    ):
        raise ValueError("Saved model failed to replay")
    pin = read("space/revision.json")
    if (
        check["model_sha256"] != pin["files"]["model.safetensors"]
        or check["test_margins"] != new
    ):
        raise ValueError("Different checkpoint or replay margins")
    stats["ranking"] = ranking(results, check["original"])
    withheld = lines("without.jsonl")
    decisions([v for r in withheld for v in r["scores"]])
    stats["without"] = without.compare(results, withheld)
    lists = lines("mentions.jsonl")
    decisions([v for r in lists for v in r["scores"]])
    stats["mentions"] = without.list_results(results, lists)
    examples = list(hearing.original())
    if [r["key"] for r in check["original"]] != [t[0] for t in examples]:
        raise ValueError("Different original questions")
    subset = read("subset.json")
    by_id = {r["id"]: r for r in results}
    selected = [by_id[k] for k in subset]
    if tuple(r["article"] for r in selected) != hearing.SUBSET:
        raise ValueError("Different comparison topics")
    keys = [
        r["id"] + "/" + kind
        for r in selected
        for kind in ("supported", "changed_question", "changed_answer")
    ] + [t[0] for t in examples]
    choices = gemma(keys)
    for name, key, threshold in (
        ("stock", "stock", 0),
        ("tuned", "stock", cut),
        ("witness", "witness", 0),
        ("strict", "witness", extra["cut"]),
    ):
        values = [x for r in selected for x in r[key]] + [
            r[key] for r in check["original"]
        ]
        choices[name] = decisions(values, threshold)
    stats["subset"] = {k: count(v[:18]) for k, v in choices.items()}
    stats["hearing"] = {k: four(v[18:]) for k, v in choices.items()}
    a, b = stats["hearing"]["plain"], stats["hearing"]["guided"]
    stats["hearing_passed"] = (
        b["complete"] >= a["complete"] + 2 and b["supported"] >= a["supported"]
    )
    return stats, {k: v[18:] for k, v in choices.items()}


def tokens(folder, data):
    from transformers import AutoTokenizer

    items = hearing.tasks(checked(data)["test"])
    header, *logs = lines("gemma.jsonl")
    if hearing.identity(items) != header or [
        t[0].split("/")[0] for t in items[:18:3]
    ] != read("subset.json"):
        raise ValueError("Changed Gemma prompt set")
    pin = read("../dissent/gemma/pin.json")
    for name, value in pin["files"].items():
        if (
            not name.endswith(".safetensors")
            and hashlib.sha256((folder / name).read_bytes()).hexdigest() != value
        ):
            raise ValueError("Changed Gemma metadata")
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    by_key = {r[0]: r for r in items}
    for b in logs:
        for key, row in zip(b["keys"], b["answers"], strict=True):
            text = hearing.ask(by_key[key], b["arm"])
            ids = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
            )["input_ids"]
            if (
                len(ids) != row["input"]
                or tok.decode(row["ids"], skip_special_tokens=True) != row["text"]
            ):
                raise ValueError("Different Gemma tokenization")
    print("Verified 100 template lengths and all decoded token sequences.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--tokenizer", type=Path)
    a = p.parse_args()
    if a.data and a.tokenizer:
        tokens(a.tokenizer, a.data)
    elif a.data or a.tokenizer:
        p.error("Supply both --tokenizer and --data")
    result, _ = audit()
    print(json.dumps(result, indent=2))
