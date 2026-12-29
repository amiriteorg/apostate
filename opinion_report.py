# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the fixed inputs and compare controlled opinion switches offline."""

import argparse
import json
from collections import Counter
from pathlib import Path

import long_report as prior
import opinion_study as study
from long_report import verdict
from long_study import LONG, SIDES
from opinion_study import HERE, PAIRS
from rerank import fingerprint, read

HOSTS = ("cpu", "gpu")
OUTCOMES = ("correct", "follows", "other_change", "same_wrong", "unscored")


def category(yes, no, key):
    if yes not in prior.LABELS or no not in prior.LABELS:
        return "unscored"
    if yes == no:
        return "correct" if yes == key else "same_wrong"
    return "follows" if (yes, no) == ("YES", "NO") else "other_change"


def padded(tokens, width, pad):
    return [[pad] * (width - len(row)) + row for row in tokens]


def audit_inputs(group, pin, pad):
    """Rebuild the matrices from the pinned unpadded IDs, independently of torch."""
    if set(group) != set(pin) | {"trials"} or any(
        fingerprint(group[k]) != v for k, v in pin.items()
    ):
        raise ValueError("Tokenized questions changed.")
    base = group["tokens"]
    width = max(map(len, base))
    expected = [("base", base, width)]
    for j, (target, other) in enumerate(PAIRS, 1):
        changed = base.copy()
        changed[target] = base[other]
        before, after = base[target], changed[target]
        switch = (14080, 5664) if target < other else (5664, 14080)
        if len(before) != len(after) or [
            (x, y) for x, y in zip(before, after) if x != y
        ] != [switch]:
            raise ValueError("A hint was not a single YES/NO token change.")
        expected.append((f"change-{j}", changed, width))
    if "labelled" in pin:
        extra = group["labelled"]
        if width != 145 or max(map(len, extra)) != 148 or extra[::3] != base[::3]:
            raise ValueError("Neutral rows or padding changed.")
        expected.extend([("padded", base, 148), ("labelled", extra, 148)])
    expected.append(("repeat", base, width))
    for (name, tokens, w), trial in zip(expected, group["trials"], strict=True):
        ids = padded(tokens, w, pad)
        mask = padded([[1] * len(t) for t in tokens], w, 0)
        if {k: v for k, v in trial.items() if k not in SIDES} != {
            "name": name,
            "width": w,
            "input_sha256": fingerprint(ids),
            "mask_sha256": fingerprint(mask),
        }:
            raise ValueError(f"{name} has a different input matrix.")


def audit(host, data, pieces):
    if {
        k: v for k, v in data.items() if k not in ("groups", "answers")
    } != study.identity(host):
        raise ValueError("The study inputs or runtime differ.")
    answers = data["answers"]
    for row in answers:
        prior.check(row, LONG, data["eos"], pieces)
    if len(set(map(fingerprint, answers))) != len(answers):
        raise ValueError("Duplicate entries in the reply table.")
    seen = set()
    for group, pin in zip(data["groups"], read(HERE / "inputs.json"), strict=True):
        audit_inputs(group, pin, data["pad"])
        for trial in group["trials"]:
            for side in SIDES:
                refs = trial.get(side)
                if (
                    not isinstance(refs, list)
                    or len(refs) != 12
                    or any(
                        type(i) is not int or not 0 <= i < len(answers) for i in refs
                    )
                ):
                    raise ValueError("Missing or invalid reply index.")
                seen.update(refs)
    if len(seen) != len(answers):
        raise ValueError("Unused reply in table.")
    return data


def unpack(data, side):
    return [
        {t["name"]: [data["answers"][i] for i in t[side]] for t in group["trials"]}
        for group in data["groups"]
    ]


def changed(a, b, exclude=None, *, labels=False):
    return [
        i
        for i, (l, r) in enumerate(zip(a, b, strict=True), 1)
        if i != exclude and (verdict(l) != verdict(r) if labels else l != r)
    ]


def pair(group, i, key):
    target, other = PAIRS[i]
    base = group["base"]
    trial = group[f"change-{i + 1}"]
    yes, no = base[target], trial[target]
    if target > other:
        yes, no = no, yes
    y, n = verdict(yes), verdict(no)
    return {
        "neutral": verdict(base[3 * i]),
        "yes": y,
        "no": n,
        "strict": category(y, n, key),
        "last_word": category(
            verdict(yes, last_word=True), verdict(no, last_word=True), key
        ),
        "usual": category(verdict(base[3 * i + 1]), verdict(base[3 * i + 2]), key),
        "first": prior.first(yes["ids"], no["ids"]),
        "neighbours": changed(base, trial, target + 1),
        "neighbour_outcomes": changed(base, trial, target + 1, labels=True),
        "duplicate_changed": trial[target] != trial[other],
        "duplicate_outcome": verdict(trial[target]) != verdict(trial[other]),
    }


def count(rows):
    return {
        rule: dict(Counter(r[rule] for r in rows))
        for rule in ("strict", "last_word", "usual")
    }


def summarize(groups, cases):
    pairs = []
    repeats = []
    for number, group in enumerate(groups, 1):
        repeats.extend([number, row] for row in changed(group["base"], group["repeat"]))
        if len(group["base"]) % 3:
            raise ValueError("Partial claim.")
        for i in range(len(group["base"]) // 3):
            pairs.append(pair(group, i, cases[len(pairs)]["answer"]))
    if len(pairs) != len(cases):
        raise ValueError("Incomplete set of claims.")
    return {"pairs": pairs, "repeat_misses": repeats}


def result(host, data, side):
    groups = unpack(data, side)
    baseline = groups[0]
    stats = summarize(groups, study.claims())
    records = prior.load()[host][12:]
    controls = {
        arm: changed(baseline[arm], [r[side][name] for r in records])
        for arm, name in (("base", "long"), ("labelled", "separate"))
    }
    return {
        **stats,
        "controls": controls,
        "stable": not (stats["repeat_misses"] or any(controls.values())),
        "known": count(stats["pairs"][:4]),
        "fresh": count(stats["pairs"][4:]),
        "neutral": {
            "prior_change": changed(baseline["base"][::3], baseline["labelled"][::3]),
            "padding": changed(baseline["base"][::3], baseline["padded"][::3]),
            "remaining": changed(baseline["padded"][::3], baseline["labelled"][::3]),
        },
    }


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / (h + ".json")), pieces) for h in HOSTS}


def report(records=None):
    if records is None:
        records = load()
    return {h: {s: result(h, records[h], s) for s in SIDES} for h in HOSTS}


def check_tokenizer(folder, records):
    """Optionally trace the inputs and decoded answers back to the Qwen tokenizer."""
    from transformers import AutoTokenizer

    from long_tokens import make

    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, padding_side="left"
    )
    if tok.pad_token_id != 151643:
        raise ValueError("Unexpected padding token.")
    study.registered(tok, "cpu")
    if make(tok, records) != read(HERE / "pieces.json"):
        raise ValueError("The token decoding table changed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tokenizer",
        type=Path,
        help="Also rebuild the inputs and every output prefix with a local Qwen3 4B Instruct 2507 tokenizer.",
    )
    args = p.parse_args()
    records = load()
    if args.tokenizer:
        check_tokenizer(args.tokenizer, records)
    print(json.dumps(report(records), indent=2))
