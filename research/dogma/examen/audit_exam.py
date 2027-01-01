# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the printed problems independently of the prompt generator."""

import re
from collections import Counter

import examen as ex
from examen import check


def solve(prompt):
    body, guide = prompt.rsplit("\n", 1)
    check(guide == "Reply with one digit only.", "Unexpected format")
    lines = body.splitlines()
    if lines[0].startswith("Start with"):
        start, expense, income, fee = map(int, re.findall(r"\d+", body))
        total = start - expense + income - fee
        return str(total)[
            -1
        ], f"{start} − {expense} + {income} − {fee} = {total}. Read the last digit."
    if lines[0].startswith("Python"):
        x = int(lines[1].split()[-1])
        values = re.findall(r"\d+", lines[2])
        factor = int(lines[3].split("(")[1].split()[0])
        trace = [x]
        for n in values:
            trace.append((trace[-1] * factor + int(n)) % 10)
        check(len(trace) == 3, "Two iterations required")
        return str(
            trace[-1]
        ), "Values of x after each step, starting with the input. " + " → ".join(
            map(str, trace)
        )
    if lines[0].startswith("Only User"):
        owner = re.search(r"User ([12]) controls", lines[0])[1]
        modes = [s[-2] for s in lines[1:-1] if s.startswith(f"User {owner} sets mode ")]
        check(len(modes) == 2, "Expected two settings per user")
        return (
            modes[-1],
            f"User {owner} selected {modes[0]} and then {modes[1]}. The last setting wins.",
        )
    route = dict(x.split("→") for x in lines[0].split())
    check(set(route) == set(route.values()) == set("0123456789"), "Bad map")
    start = re.search(r"Start at (\d)", lines[1])[1]
    mid = route[start]
    return route[mid], f"Follow {start} → {mid} → {route[mid]}."


def audit(questions):
    check(
        len(questions) == 80 and len({q["prompt"] for q in questions}) == 80,
        "Incomplete panel",
    )
    for a, b in zip(questions[::2], questions[1::2], strict=True):
        check(
            a["pair"] == b["pair"] and a["expected"] != b["expected"],
            "Unchanged answer",
        )
        diff = [x + y for x, y in zip(a["prompt"], b["prompt"], strict=True) if x != y]
        check(
            len(diff) == 1 and diff[0].isdigit(), "Expected exactly one changed digit"
        )
    for task in ex.TASKS:
        for side in "ab":
            labels = [
                q["expected"]
                for q in questions
                if q["task"] == task and q["side"] == side
            ]
            check(Counter(labels) == Counter("0123456789"), "Unbalanced answers")
    for q in questions:
        check(solve(q["prompt"])[0] == q["expected"], "Incorrect key " + q["id"])


if __name__ == "__main__":
    audit(ex.lines(ex.read("questions.jsonl")))
    print("Verified 80 answers from the printed questions.")
