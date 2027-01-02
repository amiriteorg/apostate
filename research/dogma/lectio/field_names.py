# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · vary just the fourth of six forced tokens under the plain instruction."""

import argparse
from pathlib import Path

import elements
import prefix
from lectio import check, ex, read

KEYS = {"answer": 11247, "value": 3221, "weight": 5690}


def reference():
    raw = read("prefix.jsonl")
    check(ex.sha(raw).encode() in read("FIELDS.md"), "Different starting scores")
    return ex.lines(raw)


def measure(rows, old, controls_ok):
    correct, matches = dict.fromkeys(KEYS, 0), dict.fromkeys(KEYS, 0)
    drift = []
    eligible = 0
    for q, r in zip(reversed(old), rows, strict=True):
        check(
            (q["symbol"], q["expected"]) == (r["symbol"], r["expected"]),
            "Changed target",
        )
        if q["plain_prefix"] != r["answer"]:
            drift.append(q["symbol"])
        weight = elements.WEIGHTS[int(q["expected"]) - 11]
        eligible += weight < 100
        for key in KEYS:
            value = prefix.choose(r[key])
            correct[key] += value == q["expected"]
            matches[key] += value == str(weight)
    check(eligible == 22, "Weight denominator")
    return {
        "correct": correct,
        "weight": matches,
        "drift": drift,
        "predictions": None
        if drift or not controls_ok
        else {
            "value": abs(correct["value"] - correct["answer"]) <= 3,
            "weight": matches["weight"] >= matches["answer"] + 4,
        },
    }


def collect(folder, out):
    import torch
    from collect_elements import load

    reference()
    tok, model = load(folder)
    starts = {k: [*prefix.PREFIX[:3], t, *prefix.PREFIX[4:]] for k, t in KEYS.items()}
    for key, ids in starts.items():
        check(
            tok.encode('{\n  "' + key + '": ', add_special_tokens=False) == ids,
            "Changed prefix",
        )
    with torch.inference_mode(), out.open("xb") as file:
        for q in reversed(prefix.reference()[::2]):
            tokens = tok.apply_chat_template(
                [{"role": "user", "content": q["prompt"]}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            row = {"symbol": q["case"], "expected": q["expected"]}
            for key, ids in starts.items():
                row[key] = prefix.probe(model, tokens, ids)
            file.write(ex.encode([row]))
            file.flush()
            print(q["case"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    collect(args.model, args.out)
