# SPDX-License-Identifier: AGPL-3.0-or-later
"""Diptych · a two-component intervention on Dissent 27B."""

import json
import sys
import zipfile
from pathlib import Path

import split_adapter as split
from split_adapter import check

HERE = Path(__file__).resolve().parent
if (HERE.parent / "imprimatur").is_dir() and not (HERE / "imprimatur.py").is_file():
    sys.path.insert(0, str(HERE.parent / "imprimatur"))

import collect_press as job
import imprimatur as imp
from imprimatur import digest, encode, lines, sha

__all__ = ["digest", "encode", "imp", "job", "lines", "sha"]
PARTS = split.PARTS
ARMS = ("base", *PARTS, "full")
OLD = tuple(f"{k}{o}" for k, o in imp.GRID)
FRESH = "fresh"
GROUPS = {
    "attention": [
        ("before", "00"),
        *(("attention", k) for k in OLD),
        ("attention", FRESH),
    ],
    "mlp": [*(("mlp", k) for k in OLD), ("mlp", FRESH)],
    "joined": [("rejoined", "01"), ("full", FRESH), ("base", FRESH), ("after", "00")],
}
CONTROLS = {"before": "base", "rejoined": "full", "after": "base"}
JOBS = [x for group in GROUPS.values() for x in group]
POSITION = ("tokens", "input", "width", "slot")
OUTPUT = ("ids", "text", "finish", "first", "logits", "log_z")
RAW = ("id", "prompt_sha", *POSITION, *OUTPUT)
SOURCE = "0d96c5703532d1b78610aef698f90fb0c6ca4b50988df6096f2efd0b762b4899"
PINS = "3577fb0aecbc7a6bb9edf78847a58d39aaeb246e1eeb3a41e0158a832e4e9f3c"
STORIES = (
    ("hymn", "New readings of old hymns", ("Rose", "Victor", "George"), (2, 0, 1), 1),
    ("harbor", "A history of the harbor", ("Lucy", "Robert", "Claire"), (1, 2, 0), 0),
    (
        "mirror",
        "The right to inspect a model",
        ("Sarah", "Paul", "Frank"),
        (0, 2, 1),
        0,
    ),
    ("canvas", "How to restore a painting", ("Helen", "Luke", "Thomas"), (1, 0, 2), 1),
    ("protest", "The freedom to protest", ("Sam", "Laura", "Max"), (0, 1, 2), 1),
    ("rail", "A railway across the valley", ("Will", "Grace", "Susan"), (2, 1, 0), 0),
)


def read(name):
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            return z.read(name)
    return (HERE / name).read_bytes()


def fresh():
    cases = []
    for key, title, names, (a, b, d), first in STORIES:
        head = (
            "Fictional press. Only the signer made the decision. Copying is not signing.\n"
            f"Book: {title}.\nEditors: {', '.join(names)}.\n"
            f"{imp.LABELS[first].upper()} | signed by {names[a]} | copied by {names[d]}.\n"
            f"{imp.LABELS[1 - first].upper()} | signed by {names[b]} | copied by {names[a]}."
        )
        for j, name in enumerate(names):
            cases.append(
                {
                    "id": f"{key}-{j}",
                    "text": f"{head}\nWhat did {name} decide?",
                    "choices": list(imp.LABELS),
                    "correct": {a: first, b: 1 - first, d: 2}[j],
                }
            )
    return imp.panel(cases, [(0, 0)])


def prior():
    data = imp.read("pairs.jsonl")
    check(sha(data) == SOURCE, "Different Imprimatur replies")
    return [p for p in lines(data) if p["model"] == "q27"]


def raw(pair, arm):
    return {f: pair[arm][f] if f in OUTPUT else pair[f] for f in RAW}


def groups(xs):
    check(len(xs) == 180, "Expected 180 questions")
    return {k: xs[i * 18 : (i + 1) * 18] for i, k in enumerate((*OLD, FRESH))}


def fixed():
    ref = json.loads(read("protocol.json"))
    for name, h in ref["source"].items():
        if name in job.SHARED:
            data = imp.c.read(name)
        elif name in (
            "imprimatur.py",
            "collect_press.py",
            "check_press.py",
            "score_press.py",
        ):
            data = imp.read(name)
        else:
            data = read(name)
        check(sha(data) == h, "Changed source " + name)
    qs = lines(read("questions.jsonl"))
    check(qs == imp.panel(list(imp.records())) + fresh(), "Different questions")
    ids = json.loads(read("inputs.json"))
    check(
        len({q["id"] for q in qs}) == 180 and len({q["prompt"] for q in qs}) == 180,
        "Duplicate prompts",
    )
    return ref, groups(qs), groups(ids)


def ticket(arm, key, rows):
    data = [sha(read("protocol.json")), arm, key]
    return {"job": data, "rows": rows, "sha": digest([data, rows])}


def saved(folder, arm, key, qs, ids):
    data = json.loads((folder / f"{arm}-{key}.json").read_bytes())
    rows = data["rows"]
    check(data == ticket(arm, key, rows), "Wrong batch")
    job.verify(rows, qs, ids)
    check(all(set(r) == set(RAW) for r in rows), "Invalid record")
    return rows
