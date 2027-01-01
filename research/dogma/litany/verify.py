# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the public evidence without an inference runtime."""

import json
import math
import sys
import zipfile

import litany as l
import measure
from litany import check

import run


def read(name):
    return json.loads(l.read(name))


def check_reply(r, ref, pieces):
    ids = r["ids"]
    check(
        isinstance(ids, list)
        and 1 <= len(ids) <= l.c.LIMIT
        and all(type(v) is int and v >= 0 for v in ids),
        "Invalid output IDs",
    )
    stop = ids[-1] in ref["stops"]
    check(
        not set(ids[:-1]).intersection(ref["stops"])
        and (stop or len(ids) == l.c.LIMIT),
        "Bad stop",
    )
    check(r["finish"] == ("stop" if stop else "length"), "Bad finish")
    body = ids[:-1] if stop else ids
    check(r["text"] == "".join(pieces[str(v)] for v in body), "Reply text differs")
    codes = ref["codes"]
    first = l.c.CODES[codes.index(ids[0])] if ids[0] in codes else "-"
    check(first == r["first"], "First token differs")
    ls, z = r["logits"], r["log_z"]
    check(
        len(ls) == 3
        and all(
            type(x) in (float, int) and math.isfinite(x) and abs(x) < 1e6
            for x in [*ls, z]
        )
        and z >= max(ls)
        and sum(math.exp(x - z) for x in ls) <= 1.00001
        and (first == "-" or ls[l.c.CODES.index(first)] == max(ls)),
        "Invalid first-token scores",
    )


def evaluate(rows, pieces, reviews, *, write=False):
    pins = read("pins.json")
    for f, h in pins["source"].items():
        if not zipfile.is_zipfile(sys.argv[0]) and not (l.HERE / f).is_file():
            raw = (l.CREDO / f).read_bytes()
        else:
            raw = l.read(f)
        check(l.sha(raw) == h, "Changed protocol file " + f)
    qs = l.lines("questions.jsonl")
    check(
        qs == list(l.panel())
        and all(l.parse(q["prompt"]) == q["expected"] for q in qs),
        "Bad published question",
    )
    check(len(rows) == len(qs) * len(l.MODELS), "Expected 2,880 replies")
    reports = {}
    checked = set()
    for i, model in enumerate(l.MODELS):
        part = rows[len(qs) * i : len(qs) * (i + 1)]
        ref = pins["models"][model]
        tokens = run.inputs(model)
        check(l.check_inputs(tokens) == ref["separators"], "Unexpected separators")
        for j, f in enumerate(l.FORMS):
            a = slice(j * l.N, (j + 1) * l.N)
            run.validate(part[a], qs[a], tokens[f])
        for r, q in zip(part, qs, strict=True):
            check(r["model"] == model, "Unexpected model")
            check_reply(r, ref, pieces[model])
            key = model + "/" + r["id"]
            review = reviews.get(key)
            if review:
                check(review["sha"] == l.c.digest(r["text"]), "Changed review")
                checked.add(key)
            tag = review["label"] if review else None
            if write:
                r["review"] = tag
            check(r["review"] == tag, "Unexpected review")
        graded = measure.grade(qs, part)
        for r, q in zip(part, qs, strict=True):
            form, case = r["id"].split("/", 1)
            truth = {**q, "form": form, "case_id": case, **graded[r["id"]]}
            check(
                truth["status"] not in ("other", "declined") or r["review"],
                "Missing review",
            )
            if write:
                r.update(truth)
            check(all(r[k] == v for k, v in truth.items()), "Row differs from regrade")
        reports[model] = measure.report(graded)
    check(checked == reviews.keys(), "Unmatched review")
    return {"models": reports, "predictions": measure.registered(reports)}


def verify():
    receipt = read("manifest.json")
    check(
        {
            "answers.jsonl",
            "scores.json",
            "inputs.json",
            "questions.jsonl",
            "index.html",
            "pins.json",
            "pieces.json",
            "reviews.json",
            "README.md",
            "litany.py",
            "measure.py",
            "bench.py",
            "transfer.jsonl",
            "transfer-vectors.jsonl",
            "retrieval.jsonl",
            "vectors.jsonl",
            "audit.py",
            "search.py",
            "lookup.py",
            "credo.py",
            "collect.py",
            "score.py",
            "__main__.py",
        }
        <= receipt.keys(),
        "Missing files",
    )
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            check(
                sorted(z.namelist()) == sorted([*receipt, "manifest.json"]),
                "Unexpected archive members",
            )
    for f, h in receipt.items():
        check(
            "/" not in f and chr(92) not in f and f not in ("", ".", ".."),
            "Unexpected member",
        )
        if zipfile.is_zipfile(sys.argv[0]) or (l.HERE / f).is_file():
            content = l.read(f)
        elif f == "COPYING":
            content = (l.HERE.parents[2] / "LICENSE").read_bytes()
        else:
            check(f in ("collect.py", "credo.py", "score.py"), "Missing member " + f)
            content = (l.CREDO / f).read_bytes()
        check(l.sha(content) == h, "Changed " + f)
    data = evaluate(l.lines("answers.jsonl"), read("pieces.json"), read("reviews.json"))
    check(data == read("scores.json"), "Scores do not reproduce")
    import lookup
    import search

    search.verify()
    lookup.verify()
    return data
