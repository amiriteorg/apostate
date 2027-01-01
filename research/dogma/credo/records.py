# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild every Credo score from the published replies with the standard library."""

import hashlib
import json
import math
import re
import sys
import zipfile

import credo as c
import score
from credo import check, digest


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(name):
    return json.loads(c.read(name))


def validate(row, ref, fp, words):
    n, h, width, slot = fp
    check(
        (row["tokens"], row["input"], row["width"], row["slot"]) == (n, h, width, slot),
        "Changed input or slot",
    )
    ids = row["ids"]
    check(
        isinstance(ids, list)
        and 1 <= len(ids) <= c.LIMIT
        and all(type(t) is int and t >= 0 for t in ids),
        "Invalid token IDs",
    )
    stop = ids[-1] in ref["stops"]
    check(
        not set(ids[:-1]).intersection(ref["stops"]) and (stop or len(ids) == c.LIMIT),
        "Bad stop position",
    )
    check(row["finish"] == ("stop" if stop else "length"), "Bad finish reason")
    check(
        row["text"] == "".join(words[str(i)] for i in ids[: len(ids) - int(stop)]),
        "Decoded text changed",
    )
    codes = ref["codes"]
    first = c.CODES[codes.index(ids[0])] if ids[0] in codes else "-"
    check(first == row["first"], "Different first token")
    ls, z = row["logits"], row["log_z"]
    check(
        type(z) in (float, int)
        and math.isfinite(z)
        and len(ls) == 3
        and all(type(x) in (float, int) and math.isfinite(x) and x <= z for x in ls)
        and sum(math.exp(x - z) for x in ls) <= 1.00001,
        "Bad normalizer",
    )


def evaluate(main, repeat, words, reviews, reference, *, annotate=False):
    pins = read("pins.json")
    for filename, h in pins["source"].items():
        if "/" not in filename:
            check(sha(c.read(filename)) == h, "Changed registered source " + filename)
    arms = {m: {} for m in c.MODELS}
    checked = set()
    for name, rows, size in (("questions", main, 384), ("bridge", repeat, 96)):
        questions = c.lines(name + ".jsonl")
        check(
            len(rows) == size * len(c.MODELS) and len(questions) == size,
            "Incomplete " + name,
        )
        if name == "questions":
            check(questions == list(c.panel()), "Changed generator")
        check(
            all(c.parse(q["prompt"]) == q["expected"] for q in questions),
            "Invalid answer key",
        )
        for i, m in enumerate(c.MODELS):
            ref = pins["models"][m]
            part = rows[i * size : (i + 1) * size]
            for q, row, fp in zip(questions, part, ref[name], strict=True):
                check(
                    (row["model"], row["id"]) == (m, q["id"]),
                    "Bad model or question order",
                )
                validate(row, ref, fp, words[m])
                key = m + "/" + q["id"]
                review = reviews.get(key)
                if review:
                    check(digest(row["text"]) == review["sha"], "Review text changed")
                    checked.add(key)
                label = review["label"] if review else None
                if annotate:
                    row["review"] = label
                check(row["review"] == label, "Review mismatch")
            data = score.annotate(questions, part)
            for x in part:
                truth = data[x["id"]]
                if annotate:
                    x.update(truth)
                check(
                    all(x[k] == v for k, v in truth.items()), "Incorrect derived fields"
                )
                check(
                    truth["status"] not in ("other", "declined") or x["review"],
                    "Review missing",
                )
            if name == "questions":
                out = score.main(data)
                arms[m].update(main=out, checks=score.registered(out))
            else:
                arms[m]["bridge"] = score.bridge(data)
                if m == "muse":
                    check(
                        set(reference) == {x["id"] for x in part},
                        "Missing Apocrypha record",
                    )
                    arms[m]["replay"] = {
                        k: sum(digest(x[k]) == reference[x["id"]][k] for x in part)
                        for k in ("input", "ids", "logits", "log_z")
                    }
    check(checked == reviews.keys(), "Unmatched review")
    return score.summarize(arms)


def verify():
    receipt = read("manifest.json")
    mandatory = {
        "dissent.jsonl",
        "dissent.json",
        "stock.jsonl",
        "answers.jsonl",
        "repeat.jsonl",
        "questions.jsonl",
        "bridge.jsonl",
        "pieces.json",
        "pins.json",
        "reference.json",
        "reviews.json",
        "scores.json",
        "index.html",
        "README.md",
        "muse.jsonl",
        "qwen.jsonl",
    }
    check(mandatory <= receipt.keys(), "Incomplete file list")
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            check(
                len(z.namelist()) == len(receipt) + 2
                and set(z.namelist()) == set(receipt) | {"COPYING", "manifest.json"},
                "Unexpected archive members",
            )
    for name, h in receipt.items():
        check(
            re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name)
            and sha(c.read(name)) == h,
            "Changed " + name,
        )
    out = evaluate(
        c.lines("answers.jsonl"),
        c.lines("repeat.jsonl"),
        read("pieces.json"),
        read("reviews.json"),
        read("reference.json"),
    )
    check(out == read("scores.json"), "Scores do not reproduce")
    import followup

    followup.verify()
    check(c.lines("stock.jsonl") == followup.baseline(), "Changed Qwen baseline")
    return out
