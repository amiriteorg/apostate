# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · reverse the wording of the last comparison without changing the race."""

import argparse
import itertools
import json
import re
from pathlib import Path

import forms
from lectio import check, ex, read

import pairs

SEED = 116
ARMS = ("ora", "gsq")
ENDS = ("top", "middle")
WORDS = ("beat", "lost")
CONDITIONS = tuple((end, word) for end in ENDS for word in WORDS)


def panel(seed=SEED):
    rows = []
    for q in pairs.panel(seed):
        if q["task"] != "race" or q["form"] != "plain":
            continue
        i = len(rows) // 8
        prompt = q["prompt"]
        order = pairs.finish_order(prompt)
        facts = [f"{a} beat {b}." for a, b in itertools.pairwise(order)]
        other = facts[1::2]
        if i % 2:
            other.reverse()
        original = " ".join(re.findall(r"\d+ beat \d+\.", prompt))
        # Balance each condition's position and immediate predecessor for each place.
        start = (i + (2 if q["expected"] == order[3] else 0)) % 4
        for offset in (0, 1, 3, 2):
            end, word = CONDITIONS[(start + offset) % 4]
            j = 0 if end == "top" else 2
            last = facts[j] if word == "beat" else f"{order[j + 1]} lost to {order[j]}."
            text = prompt.replace(
                original, " ".join([other[0], facts[2 - j], other[1], last])
            )
            rows.append(
                {
                    **q,
                    "id": f"wording-{seed}-{q['case']}/{end}-{word}",
                    "order": order,
                    "last": end,
                    "wording": word,
                    "prompt": text,
                    "prompt_sha": ex.sha(text.encode()),
                }
            )
    return rows


def pattern(order, end, beat, lost):
    """The first bib in 'A beat B' is the second bib in 'B lost to A'."""
    if beat is None or lost is None:
        return "invalid"
    a, b = order[:2] if end == "top" else order[2:4]
    return {
        (a, a): "earlier",
        (b, b): "later",
        (a, b): "first",
        (b, a): "second",
    }.get((beat, lost), "other")


def number(q, arm):
    mark, value = forms.grade(q, q[arm])
    return value if mark in ("right", "wrong") else None


def changes(left, right, keys, winners):
    """Both directions count. An invalid reply is a miss, never a changed integer."""
    before = {k for k in keys if left[k] == winners[k]}
    after = {k for k in keys if right[k] == winners[k]}
    valid = [k for k in keys if None not in (left[k], right[k])]
    more, fewer = [], []
    for pair in sorted({k[:-1] for k in keys}):
        races = {pair + "A", pair + "B"}
        delta = len(after & races) - len(before & races)
        if delta:
            (more if delta > 0 else fewer).append(pair)
    return {
        "to_winner": sorted(after - before),
        "from_winner": sorted(before - after),
        "more": more,
        "fewer": fewer,
        "comparable": len(valid),
        "changed": sorted(k for k in valid if left[k] != right[k]),
        "lost": sorted(k for k in keys if left[k] == keys[k] != right[k]),
        "fixed": sorted(k for k in keys if left[k] != keys[k] == right[k]),
    }


def score(rows, arm):
    keys, orders = {}, {}
    values = {key: {} for key in CONDITIONS}
    for q in rows:
        k = q["case"]
        check(
            keys.setdefault(k, q["expected"]) == q["expected"]
            and orders.setdefault(k, q["order"]) == q["order"]
            and q["pair"] == k[:-1],
            "Changed answer or standings",
        )
        values[q["last"], q["wording"]][k] = number(q, arm)
    races = [f"race-{i}" for i in range(1, 13)]
    cases = {race + side for race in races for side in "AB"}
    check(
        len(rows) == 96 and all(v.keys() == cases for v in values.values()),
        "Expected all four versions of each race question",
    )
    winners = {k: order[0] for k, order in orders.items()}
    counts = {end: {} for end in ENDS}
    for (end, word), v in values.items():
        right = {k for k in keys if v[k] == keys[k]}
        counts[end][word] = {
            "winner": sum(v[k] == winners[k] for k in keys),
            "right": len(right),
            "solved": sum({race + "A", race + "B"} <= right for race in races),
            "invalid": sum(n is None for n in v.values()),
        }
    position = {
        w: changes(values["middle", w], values["top", w], keys, winners) for w in WORDS
    }
    wording = {}
    for end in ENDS:
        beat, lost = (values[end, w] for w in WORDS)
        groups = {
            k: [] for k in ("earlier", "later", "first", "second", "other", "invalid")
        }
        for case in sorted(keys):
            groups[pattern(orders[case], end, beat[case], lost[case])].append(case)
        wording[end] = {**changes(beat, lost, keys, winners), "patterns": groups}
    return {"counts": counts, "position": position, "wording": wording}


def measure(rows, arms):
    result = {"scores": {arm: score(rows, arm) for arm in arms}}
    if len(arms) == 2:
        cross = {"comparable": 0, "changed": [], "kept": [], "lost": [], "fixed": []}
        for q in rows:
            a, b = (number(q, arm) for arm in arms)
            # A malformed answer can lose a correct answer without changing an integer.
            if a == q["expected"]:
                cross["kept" if b == a else "lost"].append(q["id"])
            elif b == q["expected"]:
                cross["fixed"].append(q["id"])
            if a is not None and b is not None:
                cross["comparable"] += 1
                if a != b:
                    cross["changed"].append(q["id"])
        result["cross"] = cross
    return result


def predictions(s):
    c = s["counts"]
    if any(c[end][word]["invalid"] > 2 for end, word in CONDITIONS):
        return None
    earlier = [len(s["wording"][end]["patterns"]["earlier"]) for end in ENDS]
    return {
        "lost": c["top"]["lost"]["winner"] - c["middle"]["lost"]["winner"] >= 6,
        "beat": c["top"]["beat"]["winner"] - c["middle"]["beat"]["winner"] >= 6,
        "specificity": earlier[0] - earlier[1] >= 6,
    }


def report(rows, receipt):
    from pairs_study import verify_streams

    inputs, mismatches = verify_streams(rows, receipt, panel(), ARMS, "WORDING.md")
    stats = measure(rows, ARMS)
    return {
        **stats,
        "input_mismatches": inputs,
        "replay_mismatches": mismatches,
        "predictions": None
        if inputs or mismatches
        else {a: predictions(stats["scores"][a]) for a in ARMS},
    }


def verify():
    rows = ex.lines(read("wording.jsonl"))
    stats = report(rows, json.loads(read("wording-checks.json")))
    check(ex.encode([stats]) == read("wording-scores.json"), "Changed wording scores")
    return rows, stats


if __name__ == "__main__":
    from pairs_study import export

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    export(p.parse_args().folder, "wording", panel(), ARMS, report)
