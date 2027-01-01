# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the paired evidence, including disabled-adapter control batches."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

import antiphon as a
from antiphon import HERE, check, l, measure, plan

# isort: split
from verify import check_reply

KEYS = ("id", "prompt_sha", *a.POSITION, *a.OUTPUT)


def raw(pair, name):
    return {k: (pair[name] if k in a.OUTPUT else pair)[k] for k in KEYS}


def check_batch(rows, form, ref, inputs, pieces):
    questions = list(l.panel((form,)))
    plan.run.validate(rows, questions, inputs[form])
    for row in rows:
        check_reply(row, ref, pieces)


def fixed():
    check(l.sha(l.read("pins.json")) == plan.PINS_SHA, "Changed pins")
    pins = json.loads(l.read("pins.json"))
    for name in ("questions.jsonl", "inputs.json"):
        check(l.sha(l.read(name)) == pins["source"][name], "Different " + name)
    qs = l.lines("questions.jsonl")
    check(
        qs == list(l.panel())
        and all(l.parse(q["prompt"]) == q["expected"] for q in qs),
        "Question mismatch",
    )
    ref = pins["models"]["qwen"]
    inputs = plan.run.inputs("qwen")
    check(l.check_inputs(inputs) == ref["separators"], "Different grid")
    return qs, ref, inputs


def evaluate(edited, disabled, pieces, reviews):
    questions, ref, inputs = fixed()
    base = plan.baseline()
    check(len(edited) == len(base) and len(disabled) == 2 * l.N, "Missing replies")
    reviewed = set()
    for i, f in enumerate(l.FORMS):
        sl = slice(i * l.N, (i + 1) * l.N)
        for group in (base[sl], edited[sl]):
            check_batch(group, f, ref, inputs, pieces)
        for r in edited[sl]:
            grade = measure.classify(r["text"], r["finish"])[1]
            if grade == "other":
                note = reviews.get(r["id"])
                check(
                    note
                    and note["sha"] == l.c.digest(r["text"])
                    and note["label"] in ("other", "declined"),
                    "Review " + r["id"],
                )
                r["review"] = note["label"]
                reviewed.add(r["id"])
    check(reviewed == reviews.keys(), "Unmatched review")
    pairs, report = a.compare(questions, base, edited, research=True)
    controls = []
    lookup = {x["id"]: x for x in base}
    for num, phase in enumerate(("before", "after")):
        subset = disabled[num * l.N : (num + 1) * l.N]
        check_batch(subset, plan.CONTROL, ref, inputs, pieces)
        for x in subset:
            check(x["phase"] == phase, "Control out of order")
            control = lookup[x["id"]]
            diff = [key for key in a.OUTPUT if x[key] != control[key]]
            controls.append(
                {
                    "phase": phase,
                    **{k: x[k] for k in KEYS},
                    "identical": not diff,
                    "differences": ",".join(diff),
                }
            )
    report.update(
        study=a.registered(pairs),
        checks={
            k: sum(r["phase"] == k and r["identical"] for r in controls)
            for k in ("before", "after")
        },
    )
    return pairs, controls, report


def receipt():
    hashes = json.loads(a.read("manifest.json"))
    required = {
        "inputs.json",
        "pins.json",
        "questions.jsonl",
        "answers.jsonl",
        "pairs.jsonl",
        "controls.jsonl",
        "scores.json",
        "evidence.json",
        "base.jsonl",
        "edit.jsonl",
        "index.html",
        "run_edit.py",
        "check_edit.py",
        "antiphon.py",
        "compare_edit.py",
        "__main__.py",
    }
    check(required <= hashes.keys(), "Incomplete release")
    packed = zipfile.is_zipfile(sys.argv[0])
    if packed:
        with zipfile.ZipFile(sys.argv[0]) as z:
            check(
                sorted(z.namelist()) == sorted([*hashes, "manifest.json"]),
                "Unexpected archive members",
            )
    for name, digest in hashes.items():
        check(
            "/" not in name and chr(92) not in name and name not in ("", ".", ".."),
            "Unexpected member",
        )
        if packed or (a.HERE / name).is_file():
            data = a.read(name)
        elif name == "style.css":
            data = (HERE.parent / name).read_bytes()
        elif name == "COPYING":
            data = (HERE.parents[2] / "LICENSE").read_bytes()
        elif name in ("collect.py", "credo.py", "score.py"):
            data = (l.CREDO / name).read_bytes()
        else:
            data = l.read(name)
        check(l.sha(data) == digest, "Changed " + name)


def verify(*, examples=True):
    pairs = a.lines(a.read("pairs.jsonl"))
    controls = a.lines(a.read("controls.jsonl"))
    meta = json.loads(a.read("evidence.json"))
    check(
        meta["peft"] == plan.PEFT
        and meta["adapter"] == plan.ADAPTER
        and meta["baseline"] == plan.BASE_SHA,
        "Wrong conditions",
    )
    rows = [raw(p, "edit") for p in pairs]
    rebuilt, checked, summary = evaluate(
        rows, controls, meta["pieces"], meta["reviews"]
    )
    check(rebuilt == pairs, "Changed pair or grade")
    check(checked == controls, "Changed control result")
    check(summary == json.loads(a.read("scores.json")), "Scores differ")
    if examples:
        for name, payload in a.retest(pairs).items():
            check(a.read(name) == payload, "Changed retest file " + name)
    for key in a.MODELS if examples else ():
        expected = [
            {
                field: (
                    pair[field] if field in ("id", "prompt_sha") else pair[key][field]
                )
                for field in ("id", "prompt_sha", "text", "finish")
            }
            for pair in pairs
        ]
        check(a.lines(a.read(key + ".jsonl")) == expected, "Example replies changed")
    return summary


def collect_files(folder, partial=False):
    for phase, form in plan.BATCHES:
        f = folder / (phase + "-" + form + ".json")
        if partial and not f.exists():
            continue
        x = json.loads(f.read_bytes())
        check(
            x["job"]
            == {
                "phase": phase,
                "form": form,
                "adapter": plan.ADAPTER,
                "base": plan.BASE_SHA,
                "peft": plan.PEFT,
            },
            "Different conditions",
        )
        check(x["sha"] == l.c.digest(x["rows"]), "Different batch")
        for r in x["rows"]:
            check(set(r) == set(KEYS), "Unexpected record")
            yield phase, r


def export(source, model, inspect, write):
    from tokenizers import Tokenizer

    _, ref, _ = fixed()
    path = model / "tokenizer.json"
    check(l.sha(path.read_bytes()) == ref["files"]["tokenizer.json"], "Wrong tokenizer")
    tok = Tokenizer.from_file(str(path))
    edited, disabled = [], []
    pieces = {}
    for phase, r in [
        *(("base", e) for e in plan.baseline()),
        *collect_files(source, inspect),
    ]:
        ids = r["ids"][:-1] if r["finish"] == "stop" else r["ids"]
        check(
            tok.decode(ids, skip_special_tokens=False) == r["text"],
            "Incorrect decoding",
        )
        for k in ids:
            pieces[str(k)] = tok.decode([k], skip_special_tokens=False)
        check_reply(r, ref, pieces)
        if phase == "edit":
            edited.append(r)
            if inspect and measure.classify(r["text"], r["finish"])[1] == "other":
                print(r["id"], ascii(r["text"]), l.c.digest(r["text"]))
        elif phase != "base":
            disabled.append({"phase": phase, **r})
    print(len(edited), "edited replies and", len(disabled), "controls decoded")
    if inspect:
        return
    reviews = json.loads(a.read("reviews.json"))
    pairs, controls, scores = evaluate(edited, disabled, pieces, reviews)
    meta = {
        "peft": plan.PEFT,
        "adapter": plan.ADAPTER,
        "baseline": plan.BASE_SHA,
        "pieces": pieces,
        "reviews": reviews,
    }
    for k, data in (
        ("pairs.jsonl", a.encode(pairs)),
        ("controls.jsonl", a.encode(controls)),
        ("scores.json", a.encode([scores])),
        ("evidence.json", a.encode([meta])),
    ):
        if write:
            with (HERE / k).open("xb") as file:
                file.write(data)
        else:
            check(data == a.read(k), "Changed " + k)
    verify(examples=False)
    print(scores["study"]["predictions"], scores["checks"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    export(args.source, args.model, args.inspect, args.write)
