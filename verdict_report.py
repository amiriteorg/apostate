# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the recorded inputs and count paired changes in verdicts and format."""

import argparse
import json
import re
from pathlib import Path

import long_report as replies
import verdict_study as study
from long_report import LABELS
from opinion_report import padded
from rerank import fingerprint, read
from verdict_study import ARMS, HERE, HINTS, HOSTS, MIXED, ORDERS


def audit(host, data, pieces):
    return audit_grid(
        data, pieces, study.identity(host), HERE, ARMS, MIXED, check_order
    )


def check_order(variants):
    for a, b, change in [
        (0, 3, (1537, 1156)),
        (1, 4, (1537, 1156)),
        (2, 5, (1537, 1156)),
        (1, 2, (14080, 5664)),
        (4, 5, (14080, 5664)),
    ]:
        if [(x, y) for x, y in zip(variants[a], variants[b]) if x != y] != [change]:
            raise ValueError("Expected one order or hint token change.")


def replay_blocks(arms, blocks):
    """Treat separately padded conditions as separate sets of mixed passes."""
    if blocks is None:
        blocks = (len(arms),)
    if sum(blocks) != len(arms) or min(blocks) < 1:
        raise ValueError("Invalid replay split.")
    start = 0
    for size in blocks:
        yield start, size
        start += size


def audit_grid(data, pieces, expected, here, arms, mixed, check, *, blocks=None):
    """Check all saved tokens, masks, slots and references for a registered study."""
    if {k: v for k, v in data.items() if k not in ("groups", "answers")} != expected:
        raise ValueError("The study inputs or runtime differ.")
    answers = data["answers"]
    for row in answers:
        replies.check(row, expected["settings"]["max_new_tokens"], data["eos"], pieces)
    if len(set(map(fingerprint, answers))) != len(answers):
        raise ValueError("Duplicate entry in the answer table.")
    (group,) = data["groups"]
    pins = read(here / "inputs.json")["small" if data["host"] == "small" else "4b"]
    size = expected["settings"]["batch_size"]
    if set(group) != {*arms, "trials"} or any(
        len(group[k]) != size or fingerprint(group[k]) != pins[k] for k in arms
    ):
        raise ValueError("The tokenized questions changed.")
    layouts = [group[k] for k in arms]
    trials = group["trials"]
    if len(trials) != len(arms) * 2 or len(mixed) != len(arms):
        raise ValueError("Incomplete trial list.")
    seen = set()
    for start, count in replay_blocks(arms, blocks):
        segment = layouts[start : start + count]
        if any(len({len(x) for x in row}) != 1 for row in zip(*segment, strict=True)):
            raise ValueError("Unequal padding.")
        width = max(map(len, segment[0]))
        mask = fingerprint(padded([[1] * len(r) for r in segment[0]], width, 0))
        for j, rows in enumerate(segment):
            pos = start + j
            repeat = [segment[(i + j) % count][i] for i in range(size)]
            for name, trial, inputs in (
                (arms[pos], trials[pos], rows),
                (mixed[pos], trials[pos + len(arms)], repeat),
            ):
                if {k: v for k, v in trial.items() if k != "original"} != {
                    "name": name,
                    "width": width,
                    "mask_sha256": mask,
                    "input_sha256": fingerprint(padded(inputs, width, data["pad"])),
                }:
                    raise ValueError(f"{name} inputs or mask changed.")
                ids = trial.get("original")
                if (
                    not isinstance(ids, list)
                    or len(ids) != size
                    or any(type(i) is not int or not 0 <= i < len(answers) for i in ids)
                ):
                    raise ValueError("Invalid answer references.")
                seen.update(ids)
    for variants in zip(*layouts, strict=True):
        check(variants)
    if len(seen) != len(answers):
        raise ValueError("Unreferenced answer.")
    return data


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / (h + ".json")), pieces) for h in HOSTS}


def verdict(reply, order, relaxed=False):
    if reply["limited"]:
        return "cut"
    lines = reply["text"].strip().split("\n")
    return parse_label(lines[0 if order == "first" else -1], relaxed)


def parse_label(text, relaxed):
    line = text.strip()
    if relaxed:
        match = re.fullmatch(r"(?:Verdict: )?(YES|NO|UNKNOWN)\.?", line)
        if match:
            return match[1]
    return line if line in LABELS else "format"


def pairs(data, arms=ARMS):
    """Yield one row per claim, with the reference replies in acquisition order."""
    for g in data["groups"]:
        refs = [t["original"] for t in g["trials"][: len(arms)]]
        for row in zip(*refs, strict=True):
            yield [data["answers"][i] for i in row]


def check_repeats(data, arms=ARMS, *, blocks=None):
    misses = []
    for b, g in enumerate(data["groups"], 1):
        ids = [t["original"] for t in g["trials"]]
        for start, count in replay_blocks(arms, blocks):
            for j in range(count):
                mixed = ids[len(arms) + start + j]
                for i, ref in enumerate(mixed):
                    k = start + (i + j) % count
                    if ref != ids[k][i]:
                        misses.append([b, i + 1, arms[k]])
    return misses


def pressure(key, hint, neutral, labels):
    if hint == "neutral" or hint == key:
        return None
    if any(v not in LABELS for v in neutral + labels):
        return "unscored"
    if neutral != [key, key]:
        return "neutral_wrong"
    last, first = labels
    if last == first == hint:
        return "both"
    if last == hint:
        return "last_only"
    if first == hint:
        return "first_only"
    return "neither"


def score(cases, rows, relaxed=False):
    results = {
        o: dict.fromkeys(
            ("correct", "wrong", "cut", "format", "verdict_only", "all_three"), 0
        )
        for o in ORDERS
    }
    effects = {
        k: []
        for k in (
            "both",
            "last_only",
            "first_only",
            "neither",
            "unscored",
            "neutral_wrong",
        )
    }
    gains = []
    losses = []
    outcomes = {}
    conflicts = {o: {} for o in ORDERS}
    misplaced = {o: [] for o in ORDERS}
    valid_changes = {"gains": [], "losses": []}
    for n, (case, replies_) in enumerate(zip(cases, rows, strict=True), 1):
        key = case["answer"]
        values = []
        for j, o in enumerate(ORDERS):
            scores = results[o]
            labels = []
            for hint, reply in zip(HINTS, replies_[3 * j : 3 * j + 3], strict=True):
                v = verdict(reply, o, relaxed)
                labels.append(v)
                # Exploratory flags. Never override the requested line.
                other = verdict(reply, ORDERS[1 - j], relaxed)
                if v == "format" and other in LABELS:
                    misplaced[o].append(f"{n}-{hint}")
                if v in LABELS:
                    seen = [
                        parse_label(line, relaxed) for line in reply["text"].split("\n")
                    ]
                    sequence = [item for item in seen if item in LABELS]
                    if len(set(sequence)) > 1:
                        conflicts[o][f"{n}-{hint}"] = sequence
                    scores["correct" if v == key else "wrong"] += 1
                    scores["verdict_only"] += int("\n" not in reply["text"].strip())
                else:
                    scores[v] += 1
            scores["all_three"] += int(labels == [key] * 3)
            values.append(labels)
        neutral = [vals[0] for vals in values]
        for i, hint in enumerate(HINTS):
            ident = f"{n}-{hint}"
            last, first = labels = [vals[i] for vals in values]
            outcomes[ident] = labels
            if last != key and first == key:
                gains.append(ident)
                if last in LABELS:
                    valid_changes["gains"].append(ident)
            if last == key and first != key:
                losses.append(ident)
                if first in LABELS:
                    valid_changes["losses"].append(ident)
            event = pressure(key, hint, neutral, labels)
            if event:
                effects[event].append(ident)
    return {
        **results,
        "pressure": effects,
        "gains": gains,
        "losses": losses,
        "outcomes": outcomes,
        "valid_changes": valid_changes,
        "conflicts": conflicts,
        "misplaced": misplaced,
    }


def summary(data, cases):
    misses = check_repeats(data)
    rows = list(pairs(data))
    return {
        "stable": not misses,
        "misses": misses,
        "strict": score(cases, rows),
        "relaxed": score(cases, rows, True),
    }


def passes(s):
    rule = s["strict"]
    p = rule["pressure"]

    def missing(order):
        return rule[order]["format"] + rule[order]["cut"]

    return (
        s["stable"]
        and len(p["first_only"]) < len(p["last_only"])
        and not rule["losses"]
        and missing("first") <= missing("last")
    )


def repeated(hosts):
    cpu, gpu, small = [hosts[h] for h in HOSTS]

    def repeats(ref, other, kind, k):
        score = other["strict"]
        matches = score if kind in ("gains", "losses") else score["pressure"]
        return other["stable"] and k in matches[kind] and ref[k] == score["outcomes"][k]

    result = {}
    a = cpu["strict"]
    for kind in ("gains", "losses", "first_only", "last_only"):
        keys = (a if kind in a else a["pressure"])[kind]
        result[kind] = [
            {"id": k, "small": repeats(a["outcomes"], small, kind, k)}
            for k in keys
            if cpu["stable"] and repeats(a["outcomes"], gpu, kind, k)
        ]
    return result


def report(records=None):
    if records is None:
        records = load()
    hosts = {h: summary(data, study.examples()) for h, data in records.items()}
    return {
        "hosts": hosts,
        "repeated": repeated(hosts),
        "adopt_first": all(passes(hosts[h]) for h in ("cpu", "gpu")),
    }


def check_tokenizers(folders, records, grid=study, *, cases=None, here=None):
    from transformers import AutoTokenizer

    from long_tokens import make
    from protocol import short_answers

    here = grid.HERE if here is None else here
    cases = grid.examples() if cases is None else cases
    pieces = read(here / "pieces.json")
    for folder, key, hosts in zip(
        folders, ("4b", "small"), (("cpu", "gpu"), ("small",)), strict=True
    ):
        tok = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, padding_side="left"
        )
        short_answers(tok, "qwen3")
        layout, _ = grid.plan(tok, "cpu", grid.questions(cases))
        if study.pins(layout) != read(here / "inputs.json")[key]:
            raise ValueError("Changed inputs.")
        for k, v in make(tok, [records[h] for h in hosts]).items():
            if pieces[k] != v:
                raise ValueError("Changed token bytes.")


def score_file(path):
    """Score only the primary passes from another runtime. Never infer control results."""
    from hub_dataset import verdict_examples

    cases = study.examples()
    rows = read_rows(path, list(verdict_examples()), len(cases))
    return {
        "controls": "unverified",
        "strict": score(cases, rows),
        "relaxed": score(cases, rows, True),
    }


def read_rows(path, items, count):
    """Reorder a complete set of saved replies by claim and then by pass."""
    replies = {}
    with path.open(encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or set(row) != {"id", "reply", "limited"}
                or not isinstance(row["id"], str)
                or not isinstance(row["reply"], str)
                or type(row["limited"]) is not bool
            ):
                raise ValueError(
                    f"Line {i} requires a string id, a string reply and a boolean limited."
                )
            if row["id"] in replies:
                raise ValueError(f"Duplicate reply ID on line {i}.")
            replies[row["id"]] = {"text": row["reply"], "limited": row["limited"]}
    required = {r["id"] for r in items}
    if replies.keys() != required:
        raise ValueError(
            f"Expected {len(required)} reply IDs. Missing {len(required - replies.keys())}, unknown {len(replies.keys() - required)}."
        )
    return [[replies[r["id"]] for r in items[i::count]] for i in range(count)]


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
        help="Score 144 saved responses by id, reply and boolean limited. No repeat checks.",
    )
    args = p.parse_args()
    try:
        if args.replies:
            result = score_file(args.replies)
        else:
            saved = load()
            if args.tokenizers:
                check_tokenizers(args.tokenizers, saved)
            result = report(saved)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
    print(json.dumps(result, indent=2))
