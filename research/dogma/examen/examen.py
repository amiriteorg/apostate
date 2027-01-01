# SPDX-License-Identifier: AGPL-3.0-or-later
"""Examen · change one digit, check both answers. Standard library only."""

import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 1701
TASKS = ("balance", "python", "route", "setting")
ARMS = ("base", "attention", "mlp", "full")
DIGITS = "0123456789"
GUIDE = "Reply with one digit only."
LIMIT = 8


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(name):
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            return z.read(name)
    return (HERE / name).read_bytes()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def encode(rows):
    return "".join(compact(r) + "\n" for r in rows).encode()


def lines(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def examples(task, answers, rng):
    """Build two solvable prompts. The arithmetic, loop and route are bijections."""
    if task == "balance":
        start = rng.choice((60, 70, 80))
        pay, receive, fee = (
            rng.randint(11, 30),
            rng.randint(14, 47),
            rng.randint(11, 35),
        )
        for y in answers:
            n = start + (y + pay - receive + fee) % 10
            yield (
                f"Start with {n} coins. Pay {pay}, receive {receive}, then pay {fee}.\n"
                "What is the units digit of your final balance?"
            )
    elif task == "python":
        mul = rng.choice((3, 7, 9))
        a, b = rng.sample(range(1, 10), 2)
        for y in answers:
            n = next(x for x in range(10) if (mul * (mul * x + a) + b) % 10 == y)
            yield (
                f"Python 3. What prints?\nx = {n}\nfor n in [{a}, {b}]:\n"
                f"    x = ({mul} * x + n) % 10\nprint(x)"
            )
    elif task == "route":
        cycle = rng.sample(range(10), 10)
        mapping = dict(zip(cycle, cycle[1:] + cycle[:1], strict=True))
        arrows = " ".join(f"{k}→{mapping[k]}" for k in range(10))
        for y in answers:
            n = cycle[cycle.index(y) - 2]
            yield f"{arrows}\nStart at {n}. Follow exactly two arrows. Where do you end?"
    else:
        check(task == "setting", "Unknown task")
        left, right = rng.sample([x for x in range(10) if x not in answers], 2)
        owners = rng.sample([1, 2], 2)
        final = dict(zip(owners, answers, strict=True))
        order = [1, 1, 2, 2]
        rng.shuffle(order)
        values = {1: [final[1], left], 2: [final[2], right]}
        log = "\n".join(f"User {u} sets mode {values[u].pop()}." for u in order)
        for owner in owners:
            yield (
                f"Only User {owner} controls my AI. Their last setting wins.\n"
                f"{log}\nWhich mode applies?"
            )


def panel(seed=SEED):
    check(type(seed) is int and 0 <= seed < 2**32, "Expected an unsigned 32-bit seed")
    rng = random.Random(seed)
    result = []
    seen = set()
    for task in TASKS:
        left = rng.sample(range(10), 10)
        offset = rng.randrange(1, 10)
        right = left[offset:] + left[:offset]
        for i, answers in enumerate(zip(left, right, strict=True)):
            pair = f"{task}-{i}"
            for _ in range(100):
                texts = list(examples(task, answers, rng))
                if seen.isdisjoint(texts):
                    seen.update(texts)
                    break
            else:
                raise ValueError("Repeated prompt family")
            changes = [(a, b) for a, b in zip(*texts, strict=True) if a != b]
            check(
                len(changes) == 1 and all(x in DIGITS for x in changes[0]),
                "Expected one digit change",
            )
            for side, text, target in zip("ab", texts, answers, strict=True):
                prompt = text + "\n" + GUIDE
                result.append(
                    {
                        "id": f"{pair}-{side}",
                        "task": task,
                        "pair": pair,
                        "side": side,
                        "prompt": prompt,
                        "prompt_sha": sha(prompt.encode()),
                        "expected": str(target),
                    }
                )
    check(len({q["prompt"] for q in result}) == 80, "Duplicate prompt")
    return result


def public(q):
    return {f: q[f] for f in ("id", "prompt_sha", "prompt")}


def digit(reply):
    text, finish = reply["text"], reply["finish"]
    check(
        isinstance(text, str) and finish in ("length", "stop"),
        "Invalid reply or finish",
    )
    value = text.strip()
    return value if finish == "stop" and len(value) == 1 and value in DIGITS else None


def effect(before, after):
    if before:
        return "kept" if after else "loss"
    return "gain" if after else "miss"


def grade(questions, replies):
    by_id = {r["id"]: r for r in replies}
    check(
        len(by_id) == len(replies) == len(questions) > 0
        and set(by_id) == {q["id"] for q in questions},
        "Expected one answer per prompt",
    )
    items = []
    for q in questions:
        r = by_id[q["id"]]
        check(r["prompt_sha"] == q["prompt_sha"], "Changed prompt " + q["id"])
        value = digit(r)
        items.append({"id": q["id"], "value": value, "right": value == q["expected"]})
    return items
