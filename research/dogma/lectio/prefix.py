# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · cross the user's format request with the assistant's first six tokens."""

import argparse
import math
from pathlib import Path

from forms import grade
from lectio import check, ex, read

PREFIX = [107, 3805, 476, 11247, 1799, 216]
DIGITS = [list(range(33, 42)), list(range(32, 42))]
CELLS = ("plain_empty", "plain_prefix", "json_empty", "json_prefix")


def choose(scores):
    """First maximum in digit order, with zero disallowed in the tens place."""
    value = ""
    for options, logits in zip(DIGITS, scores, strict=True):
        check(
            len(logits) == len(options) and all(map(math.isfinite, logits)),
            "Invalid scores",
        )
        value += str(options[logits.index(max(logits))] - 32)
    return value


def reference():
    raw = read("elements.jsonl")
    check(ex.sha(raw).encode() in read("PREFIX.md"), "Different natural replies")
    return [q for q in ex.lines(raw) if q["task"] == "number"]


def measure(rows, natural, replay_ok):
    correct = {k: [] for k in CELLS}
    failed = []
    for q, r, row in zip(natural[::2], natural[1::2], rows, strict=True):
        symbol = q["case"]
        check(
            symbol == r["case"] == row["symbol"]
            and q["expected"] == row["expected"] == r["expected"],
            "Wrong symbol or target",
        )
        values = {k: choose(row[k]) for k in CELLS}
        for key, value in values.items():
            if value == row["expected"]:
                correct[key].append(symbol)
        if (
            q["reply"]["text"][:2] != values["plain_empty"]
            or r["reply"]["ids"][:6] != PREFIX
            or [t - 32 for t in r["reply"]["ids"][6:8]]
            != list(map(int, values["json_prefix"]))
            or any(
                (values[key] == row["expected"])
                != (grade(item, item["reply"])[0] == "right")
                for key, item in (("plain_empty", q), ("json_prefix", r))
            )
        ):
            failed.append(symbol)
    gains = set(correct["json_prefix"]) - set(correct["plain_empty"])
    recovered = sorted(gains & set(correct["plain_prefix"]))
    lost = sorted(gains - set(correct["json_empty"]))
    return {
        "correct": correct,
        "control_failures": failed,
        "recovered": recovered,
        "lost": lost,
        "predictions": None
        if failed or not replay_ok
        else {"add": len(recovered) >= 9, "remove": len(lost) >= 9},
    }


def probe(model, tokens, prefix):
    start = tokens["input_ids"].shape[1]
    allowed = [[n] for n in prefix] + DIGITS
    result = model.generate(
        **tokens,
        do_sample=False,
        use_cache=True,
        max_new_tokens=len(allowed),
        prefix_allowed_tokens_fn=lambda _, ids: allowed[len(ids) - start],
        pad_token_id=2,
        return_dict_in_generate=True,
        output_scores=True,
    )
    scores = [
        x[0, choices].tolist()
        for x, choices in zip(result.scores[-2:], DIGITS, strict=True)
    ]
    check(
        result.sequences[0, start:].tolist()
        == prefix + [32 + int(d) for d in choose(scores)],
        "Unexpected decoder choice",
    )
    return scores


def collect(folder, out):
    import torch
    from collect_elements import load

    natural = reference()
    tok, model = load(folder)
    check(
        tok.decode(PREFIX) == '{\n  "answer": '
        and tok.decode(DIGITS[1]) == "0123456789",
        "Tokenizer mismatch",
    )
    with torch.inference_mode(), out.open("xb") as file:
        for i in range(0, len(natural), 2):
            q = natural[i]
            row = {"symbol": q["case"], "expected": q["expected"]}
            for item in natural[i : i + 2]:
                tokens = tok.apply_chat_template(
                    [{"role": "user", "content": item["prompt"]}],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                )
                for key, pre in (("empty", []), ("prefix", PREFIX)):
                    row[item["form"] + "_" + key] = probe(model, tokens, pre)
            file.write(ex.encode([row]))
            file.flush()
            print(q["case"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    collect(args.model, args.out)
