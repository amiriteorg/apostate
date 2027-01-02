# SPDX-License-Identifier: AGPL-3.0-or-later
"""Move one race fact and keep every other word in the same relative order."""

import argparse
import json
import re
from pathlib import Path

import forms
from lectio import check, ex, read

import pairs

SEED = 114
SLOTS = ("second", "last")


def panel(seed=SEED):
    rows = []
    for q in pairs.panel(seed):
        if q["task"] != "race" or q["form"] != "plain":
            continue
        prompt = q["prompt"]
        winner = pairs.finish_order(prompt)[0]
        facts = re.findall(r"\d+ beat \d+\.", prompt)
        (lead,) = [fact for fact in facts if fact.startswith(winner + " ")]
        others = [fact for fact in facts if fact != lead]
        check(len(others) == 3 and winner != q["expected"], "Check race facts")
        # Each race has one question starting in each condition. Alternate A and B.
        order = SLOTS if len(rows) % 8 in (0, 6) else SLOTS[::-1]
        for slot in order:
            moved = others.copy()
            moved.insert(1 if slot == "second" else 3, lead)
            text = prompt.replace(" ".join(facts), " ".join(moved))
            rows.append(
                {
                    **q,
                    "id": f"position-{seed}-{q['case']}/{slot}",
                    "slot": slot,
                    "winner": winner,
                    "prompt": text,
                    "prompt_sha": ex.sha(text.encode()),
                }
            )
    return rows


def score(rows, arm):
    correct, winners, invalid = ({s: set() for s in SLOTS} for _ in range(3))
    values = {s: {} for s in SLOTS}
    for q in rows:
        slot, case = q["slot"], q["case"]
        mark, number = forms.grade(q, q[arm])
        if mark not in ("right", "wrong"):
            invalid[slot].add(case)
            continue
        values[slot][case] = number
        if mark == "right":
            correct[slot].add(case)
        elif number == q["winner"]:
            winners[slot].add(case)
    a, b = SLOTS
    valid = values[a].keys() & values[b].keys()
    races = {q["pair"] for q in rows}
    delta = {}
    for race in races:
        cases = {race + "A", race + "B"}
        delta[race] = len(cases & winners[b]) - len(cases & winners[a])
    return {
        "slots": {
            s: {
                "right": len(correct[s]),
                "winner": len(winners[s]),
                "invalid": len(invalid[s]),
            }
            for s in SLOTS
        },
        "to_winner": sorted(winners[b] - winners[a]),
        "from_winner": sorted(winners[a] - winners[b]),
        "lost": sorted(correct[a] - correct[b]),
        "fixed": sorted(correct[b] - correct[a]),
        "comparable": len(valid),
        "changed": sorted(k for k in valid if values[a][k] != values[b][k]),
        "more": sorted(k for k in races if delta[k] > 0),
        "fewer": sorted(k for k in races if delta[k] < 0),
    }


def measure(rows, arms):
    cells = {(q["pair"], q["case"], q["slot"]) for q in rows}
    check(
        len(rows) == 48
        and cells
        == {
            (f"race-{i}", f"race-{i}{side}", slot)
            for i in range(1, 13)
            for side in "AB"
            for slot in SLOTS
        },
        "Expected two questions in both positions for all 12 races",
    )
    return {arm: score(rows, arm) for arm in arms}


def predictions(result):
    return {
        "winner": len(result["to_winner"]) - len(result["from_winner"]) >= 6,
        "races": len(result["more"]) >= 7,
        "numbers": len(result["changed"]) >= 12 if result["comparable"] == 24 else None,
    }


def report(rows, receipt):
    import pairs_study
    from muse_lectio import RUNTIME

    items = panel()
    check(ex.sha(ex.encode(items)).encode() in read("POSITION.md"), "Changed sample")
    check(
        receipt["build"] == RUNTIME and receipt["weight"] == pairs.WEIGHTS["ora"],
        "Wrong model or runtime",
    )
    for q, row in zip(items, rows, strict=True):
        check(row == {**q, "ora": row["ora"]}, "Changed fact or question")
        pairs_study.check_reply(q, row["ora"])
    mismatches = []
    for row, answer in zip(pairs.controls(rows), receipt["reverse"], strict=True):
        repeat = pairs_study.validated(row, answer, "ora")
        check(
            all(
                repeat[k] == row["ora"][k] for k in ("input", "input_sha", "tokens_sha")
            ),
            "Replay input changed",
        )
        if repeat != row["ora"]:
            mismatches.append(row["id"])
    scores = measure(rows, ["ora"])
    return {
        "scores": scores,
        "replay_mismatches": mismatches,
        "predictions": None if mismatches else predictions(scores["ora"]),
    }


def verify():
    rows = ex.lines(read("position.jsonl"))
    stats = report(rows, json.loads(read("position-checks.json")))
    check(
        ex.encode([stats]) == read("position-scores.json"), "Changed fact-order scores"
    )
    return rows, stats


def assemble(folder):
    import pairs_study
    from muse_lectio import RUNTIME

    rows = panel()
    replies = ex.lines((folder / "primary.jsonl").read_bytes())
    for q, reply in zip(rows, replies, strict=True):
        q["ora"] = pairs_study.validated(q, reply, "ora")
    receipt = {
        "build": RUNTIME,
        "weight": pairs.WEIGHTS["ora"],
        "reverse": ex.lines((folder / "reverse.jsonl").read_bytes()),
    }
    files = {
        "position.jsonl": rows,
        "position-checks.json": [receipt],
        "position-scores.json": [report(rows, receipt)],
    }
    check(not any((folder / name).exists() for name in files), "Export already exists")
    for name, records in files.items():
        with (folder / name).open("xb") as f:
            f.write(ex.encode(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    assemble(p.parse_args().folder)
