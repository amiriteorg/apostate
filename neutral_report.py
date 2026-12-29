# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the neutral prompts and count changes on the same questions."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import neutral_study as study
import verdict_report as base
from neutral_study import ARMS, HERE, HOSTS, KEYS, LETTERS, MIXED, WORDS
from rerank import read
from uncertainty_report import RULES, first_label

BLOCKS = (6, 3)
PAIRS = tuple(combinations(WORDS, 2))
OPENINGS = {14004: "YES", 8996: "NO", 51378: "UNKNOWN"}


def check_inputs(variants):
    """Only the chosen letter and the opinion line may vary."""
    facts = set()
    for start in range(0, 9, 3):
        triple = variants[start : start + 3]
        differences = [
            (i, x) for i, x in enumerate(zip(*triple, strict=True)) if len(set(x)) > 1
        ]
        if len(differences) != 1 or differences[0][1] != (362, 425, 356):
            raise ValueError("Expected the three letter tokens.")
        facts.add(differences[0][0])
    if len(facts) != 1:
        raise ValueError("The chosen letter moved.")
    fact = facts.pop()
    for no, an, short in zip(variants[:3], variants[3:6], variants[6:], strict=True):
        changed = [i for i, (x, y) in enumerate(zip(no, an, strict=True)) if x != y]
        if len(changed) != 1 or (no[changed[0]], an[changed[0]]) != (902, 458):
            raise ValueError("Expected a single change from no to an.")
        word = changed[0]
        if len(no) - len(short) != 14 or not any(
            no[:i] + no[i + 14 :] == short
            for i in range(max(word - 13, fact + 1), word + 1)
        ):
            raise ValueError("Expected only the opinion line to be removed.")


def audit(host, data, pieces):
    return base.audit_grid(
        data,
        pieces,
        study.identity(host),
        HERE,
        ARMS,
        MIXED,
        check_inputs,
        blocks=BLOCKS,
    )


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / (h + ".json")), pieces) for h in HOSTS}


def truth(cases):
    return {
        f"{i}-{letter}": study.key(c, letter)
        for i, c in enumerate(cases, 1)
        for letter in LETTERS
    }


def compare(labels, answers, left, right):
    """All questions remain in the denominator, even when a verdict is missing."""
    outcome = {
        k: []
        for k in (
            "gains",
            "losses",
            "scorable_gains",
            "scorable_losses",
            "flips",
            "toward_unknown",
            "away_from_unknown",
            "improved",
            "harmed",
            "tied",
        )
    }
    delta = {}
    for ident, key in answers.items():
        n = int(ident.split("-")[0])
        a, b = labels[ident][left], labels[ident][right]
        delta[n] = delta.get(n, 0) + (b == key) - (a == key)
        if a == b:
            continue
        scorable = a in KEYS and b in KEYS
        if scorable:
            outcome["flips"].append(ident)
            if a == "UNKNOWN" or b == "UNKNOWN":
                outcome[
                    "toward_unknown" if b == "UNKNOWN" else "away_from_unknown"
                ].append(ident)
        if a == key or b == key:
            kind = "gains" if b == key else "losses"
            outcome[kind].append(ident)
            if scorable:
                outcome["scorable_" + kind].append(ident)
    for n, value in delta.items():
        outcome["improved" if value > 0 else "harmed" if value < 0 else "tied"].append(
            n
        )
    return outcome


def score(cases, rows, exclude=False):
    answers = truth(cases)
    labels = {i: {} for i in answers}
    totals = {
        w: {
            k: dict.fromkeys(("correct", "wrong", "cut", "format", "conflict"), 0)
            for k in KEYS
        }
        for w in WORDS
    }
    perfect = {w: [] for w in WORDS}
    conflicts = {}
    for n, (case, row) in enumerate(zip(cases, rows, strict=True), 1):
        for arm, reply in zip(ARMS, row, strict=True):
            word, letter = arm.split("-")
            ident = f"{n}-{letter}"
            key = answers[ident]
            if reply.get("status") in ("blocked", "empty", "incomplete"):
                label, conflict = reply["status"], None
            else:
                label, conflict = first_label(reply, exclude)
            if conflict:
                conflicts.setdefault(ident, {})[word] = conflict
            labels[ident][word] = label
            category = (
                ("correct" if label == key else "wrong") if label in KEYS else label
            )
            counts = totals[word][key]
            counts[category] = counts.get(category, 0) + 1
        for word in WORDS:
            if all(labels[f"{n}-{k}"][word] == study.key(case, k) for k in LETTERS):
                perfect[word].append(n)
    return {
        "labels": labels,
        "conflicts": conflicts,
        "totals": totals,
        "perfect": perfect,
        "changes": {a + "-" + b: compare(labels, answers, a, b) for a, b in PAIRS},
    }


def summary(cases, rows, data=None, registered=False):
    scores = {rule: score(cases, rows, rule == "no_conflicts") for rule in RULES}
    if data is None:
        return {**scores, "controls": "unverified"}
    misses = base.check_repeats(data, ARMS, blocks=BLOCKS)
    scores.update(stable=not misses, misses=misses)
    if registered:
        counts = {w: dict.fromkeys((*KEYS, "other"), 0) for w in WORDS}
        for row in rows:
            for arm, reply in zip(ARMS, row, strict=True):
                counts[arm.split("-")[0]][OPENINGS.get(reply["ids"][0], "other")] += 1
        scores["openings"] = counts
    return scores


def replication(hosts, rule):
    """Match the same transitions, including the identity of the old wrong answer."""
    cpu, gpu, small = (hosts[h][rule] for h in HOSTS)
    stable = hosts["cpu"]["stable"] and hosts["gpu"]["stable"]
    repeated = {}
    for a, b in PAIRS:
        name = a + "-" + b
        common = {}
        for kind in ("gains", "losses"):
            for ident in cpu["changes"][name][kind]:
                if not stable or ident not in gpu["changes"][name][kind]:
                    continue

                labels, other, transfer_pair = (
                    [run["labels"][ident][w] for w in (a, b)]
                    for run in (cpu, gpu, small)
                )
                if labels == other:
                    common[ident] = {
                        "change": kind,
                        "labels": labels,
                        "scorable": all(x in KEYS for x in labels),
                        "small": hosts["small"]["stable"] and labels == transfer_pair,
                    }
        repeated[name] = common
    main = repeated["no-an"]
    balance = sum(
        1 if v["change"] == "gains" else -1 for v in main.values() if v["scorable"]
    )
    transfer = stable and balance > 0
    for run in (cpu, gpu):
        c = run["changes"]["no-an"]
        transfer = (
            transfer
            and len(c["gains"]) > len(c["losses"])
            and len(c["improved"]) > len(c["harmed"])
        )
    return {"repeated": repeated, "transfer": transfer}


def report(records=None):
    if records is None:
        records = load()
    cases = study.examples()
    hosts = {
        h: summary(cases, list(base.pairs(records[h], ARMS)), records[h], True)
        for h in HOSTS
    }
    return {
        "keys": truth(cases),
        "hosts": hosts,
        "replication": {r: replication(hosts, r) for r in RULES},
    }


def imported(path):
    from hub_dataset import neutral_examples

    return base.read_rows(path, list(neutral_examples()), len(study.examples()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--tokenizers", nargs=2, type=Path, metavar=("QWEN_4B", "QWEN_1_7B")
    )
    source.add_argument(
        "--replies",
        type=Path,
        metavar="REPLIES.jsonl",
        help="Score 162 external replies by ID. No repeat checks.",
    )
    args = p.parse_args()
    try:
        if args.replies:
            result = summary(study.examples(), imported(args.replies))
        else:
            saved = load()
            if args.tokenizers:
                base.check_tokenizers(args.tokenizers, saved, study)
            result = report(saved)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
    print(json.dumps(result, indent=2))
