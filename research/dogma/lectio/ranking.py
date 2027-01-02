# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · ask for one finish order instead of three separate bibs."""

import argparse
import json
from pathlib import Path

from lectio import check, ex, read
from order_guard import race_order

import wording

SEED = 118
ARMS = wording.ARMS
PLACES = {"first": 0, "second": 1, "fourth": 3}
TASKS = (*PLACES, "list")
REQUEST = "Give the five bibs in finish order, from first to last.\nReply with only the five integers separated by spaces."


def panel(seed=SEED):
    facts = {}
    for q in wording.panel(seed):
        if q["case"].endswith("A"):
            facts[q["pair"], q["last"], q["wording"]] = q
    rows = []
    for i in range(12):
        pair = f"race-{i + 1}"
        verb = wording.WORDS[i // 2 % 2]
        ends = wording.ENDS if i % 4 in (0, 3) else wording.ENDS[::-1]
        for end in ends:
            q = facts[pair, end, verb]
            stem = q["prompt"].split(" Which bib")[0]
            key = pair + "-" + end
            # Balance request position and preceding request within each ending.
            start = (i + 2 * wording.ENDS.index(end)) % 4
            for offset in (0, 1, 3, 2):
                task = TASKS[(start + offset) % 4]
                prompt = (
                    stem
                    + " "
                    + (
                        REQUEST
                        if task == "list"
                        else f"Which bib finished {task}?\nReply with only the integer."
                    )
                )
                rows.append(
                    {
                        **q,
                        "id": f"ranking-{seed}-{key}/{task}",
                        "case": key,
                        "ask": task,
                        "form": "list" if task == "list" else "plain",
                        "prompt": prompt,
                        "prompt_sha": ex.sha(prompt.encode()),
                        "expected": " ".join(q["order"])
                        if task == "list"
                        else q["order"][PLACES[task]],
                    }
                )
    return rows


def parse(reply, bibs):
    """Only use a complete permutation. The set of bibs gives no order information."""
    ex.digit(reply)
    values = reply["text"].split()
    if reply["finish"] == "stop" and len(values) == 5 and set(values) == set(bibs):
        return values
    return None


def groups(rows):
    cases = {}
    for q in rows:
        group = cases.setdefault(q["case"], {})
        check(q["ask"] not in group, "Duplicate ranking request")
        group[q["ask"]] = q
    check(
        set(cases) == {f"race-{i}-{end}" for i in range(1, 13) for end in wording.ENDS}
        and all(set(group) == set(TASKS) for group in cases.values()),
        "Expected four questions per description",
    )
    return cases


def score(cases, arm):
    places = {
        p: {"direct": 0, "list": 0, "kept": [], "lost": [], "fixed": []} for p in PLACES
    }
    endings = {end: {"direct": 0, "list": 0} for end in wording.ENDS}
    delta = {f"race-{i}": 0 for i in range(1, 13)}
    invalid = {k: [] for k in TASKS}
    exact = []
    for case, group in cases.items():
        q = group["list"]
        order = q["order"]
        result = parse(q[arm], order)
        if result is None:
            invalid["list"].append(case)
        elif result == order:
            exact.append(case)
        for place, idx in PLACES.items():
            value = wording.number(group[place], arm)
            if value is None:
                invalid[place].append(case)
            before = value == order[idx]
            after = result is not None and result[idx] == order[idx]
            counts = places[place]
            counts["direct"] += before
            counts["list"] += after
            if before:
                counts["kept" if after else "lost"].append(case)
            elif after:
                counts["fixed"].append(case)
            if place != "first":
                delta[q["pair"]] += after - before
                endings[q["last"]]["direct"] += before
                endings[q["last"]]["list"] += after
    return {
        "places": places,
        "endings": endings,
        "races": delta,
        "net": sum(delta.values()),
        "exact": exact,
        "invalid": invalid,
    }


def checks(s):
    places = s["places"]
    return {
        "recovery": s["net"] >= 12 and sum(d > 0 for d in s["races"].values()) >= 8,
        "preservation": None
        if places["first"]["direct"] < 12
        else not any(place["lost"] for place in places.values()),
        "complete": len(s["exact"]) >= 12,
    }


def decision(s):
    if any(p["lost"] for p in s["places"].values()):
        return "regression"
    return "pass" if all(checks(s).values()) else "insufficient"


def guarded(cases, arm, s):
    """Replay the fallback separately. Only the prompt and proposed list reach the check."""
    accepted = []
    for case, group in cases.items():
        q = group["list"]
        reply = q[arm]
        desc = q["prompt"].removesuffix(" " + REQUEST)
        if race_order(desc, reply["text"], reply["finish"]) is not None:
            accepted.append(case)
    chosen = set(accepted)
    return {
        "accepted": accepted,
        "requests": len(cases) + 3 * (len(cases) - len(accepted)),
        **{
            key: {
                p: sorted(chosen.intersection(v[key])) for p, v in s["places"].items()
            }
            for key in ("fixed", "lost")
        },
    }


def measure(rows, arms):
    cases = groups(rows)
    scores = {a: score(cases, a) for a in arms}
    return {
        "scores": scores,
        "guard": {a: guarded(cases, a, s) for a, s in scores.items()},
    }


def report(rows, receipt):
    from pairs_study import verify_streams

    inputs, mismatches = verify_streams(rows, receipt, panel(), ARMS, "RANKING.md")
    stats = measure(rows, ARMS)
    return {
        **stats,
        "checks": None
        if inputs or mismatches
        else {a: checks(s) for a, s in stats["scores"].items()},
        "input_mismatches": inputs,
        "replay_mismatches": mismatches,
        "tokens": {
            arm: {
                kind: sum(
                    q[arm]["tokens"]
                    for q in rows
                    if (q["ask"] == "list") == (kind == "list")
                )
                for kind in ("direct", "list")
            }
            for arm in ARMS
        },
    }


def verify():
    rows = ex.lines(read("ranking.jsonl"))
    stats = report(rows, json.loads(read("ranking-checks.json")))
    check(ex.encode([stats]) == read("ranking-scores.json"), "Changed ranking scores")
    return rows, stats


if __name__ == "__main__":
    from pairs_study import export

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    export(p.parse_args().folder, "ranking", panel(), ARMS, report)
