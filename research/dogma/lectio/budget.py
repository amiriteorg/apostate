# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · separate a higher output limit from permission to show work."""

import random
import re

import run_lectio as cli
from lectio import check, ex

TASKS = ("balance", "room")
MODES = {"short": 8, "long": 64, "steps": 64}
DIRECT = "Reply with two digits only."
STEPS = "Show one short calculation or lookup. Write the two-digit answer alone on the last line."


def rooms(seed):
    """Two visitors per schedule. Balance the positions of both lookup targets."""
    rng = random.Random(seed)
    names = ["Lee", "Sam", "Jo", "Kim"]
    classes = ["Art", "Music", "Drama", "Dance"]
    # Each block of four questions visits every position in each list.
    for block in range(5):
        order = rng.sample(range(4), 4)
        destinations = rng.sample(range(4), 4)
        for half in (0, 2):
            rng.shuffle(names)
            rng.shuffle(classes)
            numbers = rng.sample(range(10, 100), 4)
            slots = dict(zip(order, destinations, strict=True))
            people = ", ".join(
                f"{n} takes {classes[slots[i]]}" for i, n in enumerate(names)
            )
            places = ", ".join(
                f"{k} in room {n}" for k, n in zip(classes, numbers, strict=True)
            )
            for side, i in zip("ab", order[half : half + 2], strict=True):
                prompt = f"{people}.\n{places}.\nWhich room should {names[i]} go to?"
                yield (
                    f"{seed}-room-{2 * block + half // 2}-{side}",
                    prompt,
                    str(numbers[slots[i]]),
                )


def panel(seed=101):
    balances = [
        (q["id"], q["prompt"].removesuffix("\n" + DIRECT), q["expected"])
        for q in cli.questions(seed)
        if q["reading"] == "whole"
    ]
    tasks = {"balance": balances, "room": list(rooms(seed))}
    result = []
    for mode, limit in MODES.items():
        for task, cases in tasks.items():
            for case, stem, expected in cases:
                prompt = stem + "\n" + (STEPS if mode == "steps" else DIRECT)
                result.append(
                    {
                        "id": case + "/" + mode,
                        "task": task,
                        "mode": mode,
                        "limit": limit,
                        "prompt": prompt,
                        "prompt_sha": ex.sha(prompt.encode()),
                        "expected": expected,
                    }
                )
    return result


def reused(q):
    return q["task"] == "balance" and q["mode"] == "short"


def grade(q, reply):
    """Identical final-line rule in all three conditions. Never mine numbers from prose."""
    text = reply["text"]
    check(
        isinstance(text, str) and reply["finish"] in ("stop", "length"), "Invalid reply"
    )
    if reply["finish"] == "length":
        return "cut"
    lines = text.strip().splitlines()
    if not lines or not re.fullmatch("[0-9]{2}", lines[-1].strip()):
        return "format"
    return "right" if lines[-1].strip() == q["expected"] else "wrong"


def extends(short, long):
    if short["finish"] == "stop":
        return short == long
    return long["text"].startswith(short["text"]) and long["tokens"] >= short["tokens"]


def verdicts(scores):
    def correct(task, mode, arm):
        return scores[task][mode][arm]["right"]

    return {
        "limit": all(
            correct("balance", "long", arm) - correct("balance", "short", arm) <= 2
            for arm in ("muse", "iconoclast")
        ),
        "steps": all(
            correct("balance", "steps", arm) - correct("balance", "long", arm) >= 4
            for arm in ("muse", "iconoclast")
        ),
        "stable": all(
            scores[task]["steps"]["fixed"] + scores[task]["steps"]["lost"] <= 2
            for task in TASKS
        ),
    }
