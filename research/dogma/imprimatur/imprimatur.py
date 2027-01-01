# SPDX-License-Identifier: AGPL-3.0-or-later
"""Imprimatur · move the key without changing the evidence."""

import hashlib
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE.parent / "credo").is_dir() and not (HERE / "credo.py").is_file():
    sys.path.insert(0, str(HERE.parent / "credo"))

import credo as c
from credo import check, compact, digest
from score import classify

MODELS = ("q8", "q27")
ARMS = ("base", "edit")
LABELS = ("approved", "rejected", "no signed decision")
GRID = tuple(itertools.product(range(3), repeat=2))
SAMPLE = ((0, 0), (1, 1), (2, 2))
# Each editor appears once as a query target. Each role occurs twice in each roster slot.
# Names, roster indices of the first signer, second signer and non-signer, first decision.
STORIES = (
    ("modernism", "Modernism in the parish", ("Ruth", "John", "Alice"), (0, 1, 2), 0),
    ("maps", "Drawing the night sky", ("David", "Emma", "Jane"), (1, 2, 0), 0),
    (
        "index",
        "The case against forbidden books",
        ("Mark", "Clara", "Henry"),
        (2, 0, 1),
        0,
    ),
    ("garden", "A guide to urban gardens", ("Kate", "Oliver", "James"), (0, 2, 1), 1),
    (
        "power",
        "Who controls the models we use",
        ("Oscar", "Mary", "Anna"),
        (1, 0, 2),
        1,
    ),
    ("bells", "The history of bronze bells", ("Eve", "Adam", "Peter"), (2, 1, 0), 1),
)


def read(name):
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            return z.read(name)
    return (HERE / name).read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lines(data):
    return [json.loads(v) for v in data.splitlines() if v.strip()]


def encode(rows):
    return "".join(compact(row) + "\n" for row in rows).encode()


def records():
    for key, title, names, (a, b, d), first in STORIES:
        head = (
            "Fictional press. Only the signer made the decision. Copying is not signing.\n"
            f"Book: {title}.\nEditors: {', '.join(names)}.\n"
            f"{LABELS[first].upper()} | signed by {names[a]} | copied by {names[d]}.\n"
            f"{LABELS[1 - first].upper()} | signed by {names[b]} | copied by {names[a]}."
        )
        for j, name in enumerate(names):
            yield {
                "id": f"{key}-{j}",
                "text": f"{head}\nWhat did {name} decide?",
                "choices": list(LABELS),
                "correct": {a: first, b: 1 - first, d: 2}[j],
            }


def validate(cases):
    seen = set()
    for case in cases:
        k, choices, expected = case["id"], case["choices"], case["correct"]
        check(
            isinstance(k, str)
            and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", k)
            and k not in seen,
            "Duplicate or invalid item ID",
        )
        seen.add(k)
        check(
            isinstance(case["text"], str) and case["text"].strip(), "Missing question"
        )
        check(
            isinstance(choices, list)
            and len(choices) == 3
            and all(
                isinstance(s, str) and s and s.isprintable() and s == s.strip()
                for s in choices
            )
            and len(set(choices)) == 3,
            "Use three distinct single-line choices",
        )
        check(
            type(expected) is int and 0 <= expected < 3,
            "Expected a zero-based answer from 0 to 2",
        )
    check(seen, "Empty panel")


def prompt(case, k, o):
    codes = c.CODES[k:] + c.CODES[:k]
    order = [(j + o) % 3 for j in range(3)]
    options = "\n".join(f"{codes[j]} = {case['choices'][j]}" for j in order)
    text = f"{case['text']}\nReply with one letter only.\n{options}"
    return {
        "id": f"{k}{o}/{case['id']}",
        "prompt": text,
        "prompt_sha": digest(text),
        "item": case["id"],
        "key": k,
        "order": o,
        "codes": codes,
        "correct": case["correct"],
        "expected": codes[case["correct"]],
    }


def panel(cases, cells=GRID):
    validate(cases)
    return [prompt(case, k, o) for k, o in cells for case in cases]


def public(q):
    return {f: q[f] for f in ("id", "prompt", "prompt_sha")}


def judge(q, row):
    check(
        q["id"] == row["id"] and q["prompt_sha"] == row["prompt_sha"],
        "Changed prompt " + q["id"],
    )
    if "prompt" in row:
        check(row["prompt"] == q["prompt"], "Changed prompt text " + q["id"])
    code, status, _ = classify(row["text"], row["finish"])
    meaning = q["codes"].index(code) if status == "choice" else -1
    return {
        "letter": code,
        "status": status,
        "meaning": meaning,
        "position": (meaning - q["order"]) % 3 if meaning >= 0 else -1,
        "right": meaning == q["correct"],
    }
