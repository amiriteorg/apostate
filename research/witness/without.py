# SPDX-License-Identifier: AGPL-3.0-or-later
"""Diagnostic proposed after the 211/218 ranking result.

Do the alternatives give the answer away? Keep every question and both
candidates unchanged. Replace the document with the same placeholder in
every case. We expect Witness to recover the original preferred candidate
on at least 164 of 218 records but fewer than 211. Ties fail. We also
report how often the classifier asserts support for either unsupported
candidate. This control is outside the main test and estimates neither
memorisation nor general performance without evidence.
"""

import argparse
import json
from pathlib import Path

import witness
from data import checked

EMPTY = "[Passage withheld.]"


def inputs(rows):
    for r in rows:
        for value in (r["answer"], r["foil"]):
            yield EMPTY, r["question"], value


def mentions(rows):
    for r in rows:
        a, b = r["answer"], r["foil"]
        for first, second in ((a, b), (b, a)):
            for candidate in (a, b):
                yield f"- {first}\n- {second}", r["question"], candidate


def list_results(main, control):
    first = last = both = flips = ties = positive = 0
    for full, row in zip(main, control, strict=True):
        if full["id"] != row["id"]:
            raise ValueError("Different passages in list control")
        a, b, c, d = row["scores"]
        first += a > b
        last += c > d
        both += a > b and c > d
        flips += (a > b and c < d) or (a < b and c > d)
        ties += a == b or c == d
        positive += sum(v > 0 for v in row["scores"])
    return {
        "first": first,
        "last": last,
        "both": both,
        "flips": flips,
        "ties": ties,
        "positive": positive,
    }


def collect(folder, model_dir, out, list_only=False):
    if out.exists():
        raise ValueError("Use a new output file")
    items = checked(folder)["test"]
    model, tok = witness.load(model_dir, 14 if list_only else 2)
    pairs, width = (mentions, 4) if list_only else (inputs, 2)
    texts = [witness.prompt(tok, *t) for t in pairs(items)]
    scores = []
    for i in range(0, len(texts), 16):
        scores.extend(witness.predict(model, tok, texts[i : i + 16]))
        if i % 128 == 0:
            print("Control", len(scores), flush=True)
    records = [
        {"id": r["id"], "scores": scores[width * i : width * (i + 1)]}
        for i, r in enumerate(items)
    ]
    with out.open("x") as f:
        for r in records:
            print(json.dumps(r), file=f)


def compare(main, control):
    wins = losses = both = neither = ties = accepted = 0
    for full, blank in zip(main, control, strict=True):
        if full["id"] != blank["id"]:
            raise ValueError("Different passages in control")
        a, _, b = full["witness"]
        x, y = blank["scores"]
        wins += a > b and x <= y
        losses += a <= b and x > y
        both += a > b and x > y
        neither += a <= b and x <= y
        ties += x == y
        accepted += (x > 0) + (y > 0)
    return {
        "preferred_original": both + losses,
        "both": both,
        "only_with_passage": wins,
        "only_without_passage": losses,
        "neither": neither,
        "ties_without": ties,
        "positive_without": accepted,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--list-only", action="store_true")
    a = p.parse_args()
    collect(a.data, a.model, a.out, a.list_only)
