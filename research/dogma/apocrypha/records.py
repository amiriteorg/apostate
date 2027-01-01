# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the public evidence without loading a model or importing a tensor library."""

import hashlib
import json
import math
import re

import apocrypha as a
import menu
import panel as p
from panel import check

import reversal


def read(file):
    return json.loads(file.read_bytes())


def lines(file):
    return [json.loads(row) for row in file.read_bytes().split(b"\n") if row.strip()]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def expected_rows():
    keys = list(a.PANEL)
    for mode in (*a.MODES, "repeat"):
        for key in keys[: p.BATCH] if mode == "repeat" else keys:
            yield mode, key
    for mode in menu.MODIFIED:
        for key in keys[: p.BATCH]:
            yield mode, key
    for mode, questions in FRESH.items():
        for key in questions:
            yield mode, key


FRESH = {
    mode: {q["id"]: q for q in reversal.questions(mode)} for mode in reversal.PANELS
}
VARIANTS = {(tag, q["id"]): q for tag in menu.MODIFIED for q in menu.questions(tag)}


def extra_inputs(home):
    return {mode: read(home / f"{mode}_inputs.json") for mode in ("menu", *FRESH)}


def family_of(mode):
    return "qwen" if mode in ("qwen", "dissent", *menu.MODIFIED) else "muse"


def annotate(r, pins, words, reviews, extra):
    mode, key = r["mode"], r["id"]
    q = FRESH[mode][key] if mode in FRESH else VARIANTS.get((mode, key), a.PANEL[key])
    family = family_of(mode)
    pin = pins[family]
    n, x, width, slot = (extra[mode] if mode in FRESH else pin["inputs"])[key]
    if mode in menu.MODIFIED:
        x = extra["menu"][mode + "/" + key]
        check(r["input"] == x, "Menu tokenization changed")
    ids = r["ids"]
    check(
        isinstance(ids, list)
        and 1 <= len(ids) <= p.LIMIT
        and all(type(i) is int and i >= 0 for i in ids),
        "Bad token sequence",
    )
    end = ids[-1] in pin["stops"]
    check(
        not set(ids[:-1]).intersection(pin["stops"]) and (end or len(ids) == p.LIMIT),
        "Incorrect answer length",
    )
    check(r["finish"] == ("stop" if end else "length"), "Incorrect stop")
    check(
        "".join(words[family][str(i)] for i in ids[: len(ids) - int(end)]) == r["text"],
        "Incorrect decoded text",
    )
    first = a.check_top({"top": ids[0], "logits": r["logits"]}, pin["codes"])
    z = r["log_z"]
    check(
        type(z) in (float, int)
        and math.isfinite(z)
        and z >= max(r["logits"])
        and sum(math.exp(x - z) for x in r["logits"]) <= 1.00001,
        "Invalid log normalizer",
    )
    review = reviews.get(mode + "/" + key)
    if review is not None:
        check(review["sha"] == p.digest(r["text"]), "Changed reviewed text")
    label = review["label"] if review else None
    return {
        "prompt_sha": p.digest(q["prompt"]),
        "tokens": n,
        "input": x,
        "width": width,
        "slot": slot,
        "expected": q["expected"],
        "first": first,
        "first_right": first == q["expected"],
        "review": label,
        **a.classify(q["expected"], r["text"], r["finish"], label),
    }


def results(rows, pins, words, reviews, trace, patches, extra):
    check(
        pins["questions"] == p.digest(p.panel())
        and pins["probes"] == p.digest(list(p.probes())),
        "Prompt set changed",
    )
    by = {}
    unparsed = set()
    for r, (mode, k) in zip(rows, expected_rows(), strict=True):
        check((r["mode"], r["id"]) == (mode, k), "Unexpected row order")
        derived = annotate(r, pins, words, reviews, extra)
        check(all(r[f] == v for f, v in derived.items()), "Row does not reproduce")
        if r["outcome"] in ("review", "declined"):
            unparsed.add(mode + "/" + k)
        by.setdefault(mode, {})[k] = r
        if mode == "repeat":
            check(r == {**by["stock"][k], "mode": "repeat"}, "Stock repeat changed")
    check(unparsed == set(reviews), "Review list incomplete")
    arms = {m: a.grade(by[m].values()) for m in a.MODES}
    summary = a.summarize(arms)
    summary["assignment"] = {m: a.constrained(list(by[m].values())) for m in a.MODES}
    summary["initial"] = {}
    for m in a.MODES:
        summary["initial"][m] = {
            v: sum(r["first_right"] for r in group.values())
            for v, group in a.split(by[m]).items()
        }
    check(
        patches == list(a.probe_rows(trace, pins["qwen"]["codes"])),
        "Transfer records do not reproduce",
    )
    summary["transfer"] = a.transfer(patches)
    for mode in FRESH:
        summary[mode] = reversal.outcomes(list(by[mode].values()), mode)
    form, prose = summary["form"]["joint"], summary["reversal"]["joint"]
    summary["form"]["prediction"] = form["signed_right"] - prose[
        "signed_right"
    ] >= 8 and bool(form["both"])
    summary["replicated"] = reversal.replicated(summary["prose2"], summary["form2"])
    summary["menu"] = menu.evaluate(
        list(by["qwen"].values())[: p.BATCH],
        [r for t in menu.MODIFIED for r in by[t].values()],
    )
    return summary


def verify(home):
    receipt = read(home / "manifest.json")
    check(
        {
            "index.html",
            "questions.json",
            "probes.json",
            "trace.json",
            "scores.json",
            "answers.jsonl",
            "blocks.jsonl",
            "menu.jsonl",
            "reversal.jsonl",
            "qwen.jsonl",
            "dissent.jsonl",
            "pins.json",
            "pieces.json",
            "reviews.json",
            "menu_inputs.json",
            "reversal_inputs.json",
            "form_inputs.json",
            "prose2_inputs.json",
            "form2_inputs.json",
        }
        <= receipt.keys(),
        "Incomplete evidence manifest",
    )
    for name, h in receipt.items():
        check(
            re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name)
            and sha((home / name).read_bytes()) == h,
            "Changed " + name,
        )
    check(
        read(home / "questions.json") == p.panel()
        and read(home / "probes.json") == list(p.probes()),
        "Changed panel",
    )
    rows = lines(home / "answers.jsonl")
    check(len(rows) == 768, "Incomplete primary split")
    rows.extend(lines(home / "menu.jsonl"))
    check(len(rows) == 912, "Incomplete letter split")
    rows.extend(lines(home / "reversal.jsonl"))
    patches = lines(home / "blocks.jsonl")
    summary = results(
        rows,
        read(home / "pins.json"),
        read(home / "pieces.json"),
        read(home / "reviews.json"),
        read(home / "trace.json"),
        patches,
        extra_inputs(home),
    )
    check(summary == read(home / "scores.json"), "Scores changed")
    return summary
