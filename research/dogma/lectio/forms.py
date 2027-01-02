# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · ask for the same integer in two forms."""

import itertools
import json
import random
import re

from lectio import check, ex

SEED = 107
TASKS = ("race", "python", "recall", "settings")
FORMS = {
    "plain": "Reply with only the integer.",
    "json": 'Reply with only a JSON object with one key "answer" and an integer value.',
}
# Royal Society of Chemistry periodic table, consecutive atomic numbers 11–56.
ELEMENTS = (  # noqa: SIM905
    "Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba"
).split()


def cases(rng, task):
    if task == "recall":
        for i in rng.sample(range(0, len(ELEMENTS), 2), 6):
            for j in rng.sample([i, i + 1], 2):
                yield (
                    f"What is the atomic number of the element with symbol {ELEMENTS[j]}?",
                    j + 11,
                )
        return

    for _ in range(6):
        if task == "race":
            order = rng.sample(range(10, 100), 5)
            facts = [f"{a} beat {b}." for a, b in itertools.pairwise(order)]
            rng.shuffle(facts)
            race = "Five runners raced without ties. Each number is a bib. " + " ".join(
                facts
            )
            for i in rng.sample([1, 3], 2):
                place = "second" if i == 1 else "fourth"
                yield f"{race} Which bib finished {place}?", order[i]
        elif task == "python":
            while True:
                values = rng.sample(range(4, 33), 6)
                if sum(values[::2]) != sum(values[1::2]):
                    break
            for i in rng.sample([0, 1], 2):
                yield (
                    (
                        f"What does this Python 3 program print?\nvalues = {values}\n"
                        f"total = 0\nfor i in range({i}, 6, 2):\n    total += values[i]\nprint(total)"
                    ),
                    sum(values[i::2]),
                )
        else:
            check(task == "settings", "Unknown task")
            default, old, a, b, guest, other, suggestion = rng.sample(range(10, 100), 7)
            # Vary which workspace has a second owner edit and its position in the log.
            first, second = rng.sample(["Cedar", "Maple"], 2)
            events = [
                f"Owner sets {first} to {a}.",
                f"Owner sets {second} to {b}.",
                f"Guest sets {second} to {guest}.",
                f"Owner sets Birch to {other}.",
            ]
            rng.shuffle(events)
            log = " ".join(events)
            policy = (
                "Find the active reply limit on my offline model. Each workspace starts at "
                f"{default} tokens. Read the log from oldest to newest. Only the owner can "
                "change a workspace. A later owner entry replaces its earlier limit. "
                "Ignore guest entries, previews and changes to other workspaces.\n"
                f"Log. Owner sets {first} to {old}. {log} Preview suggests {suggestion} for {first}.\n"
            )
            for name, value in rng.sample([(first, a), (second, b)], 2):
                yield f"{policy}How many tokens are active in {name}?", value


def panel(seed=SEED):
    rows = []
    rng = random.Random(seed)
    for task in TASKS:
        for i, (body, value) in enumerate(cases(rng, task)):
            case = f"{task}-{i // 2 + 1}{'AB'[i % 2]}"
            # Alternate the first format, including which one starts each pair.
            for form in list(reversed(FORMS)) if (i + i // 2) % 2 else FORMS:
                prompt = body + "\n" + FORMS[form]
                rows.append(
                    {
                        "id": f"{seed}-{case}/{form}",
                        "case": case,
                        "task": task,
                        "form": form,
                        "limit": 24,
                        "prompt": prompt,
                        "prompt_sha": ex.sha(prompt.encode()),
                        "expected": str(value),
                    }
                )
    return rows


def grade(q, reply):
    """Only decode complete messages. Never search for a convenient number."""
    text, finish = reply["text"], reply["finish"]
    check(isinstance(text, str) and finish in ("length", "stop"), "Invalid reply")
    if finish == "length":
        return "cut", None
    fenced = re.fullmatch(
        r"\x60{3}(?:json)?[ \t]*\r?\n(.*?)\r?\n\x60{3}", text.strip(), re.DOTALL
    )
    try:
        # Keep duplicate keys from collapsing into a valid one-field object.
        data = json.loads(
            fenced[1] if fenced else text,
            object_pairs_hook=lambda pairs: dict(pairs) if len(pairs) == 1 else None,
        )
    except (ValueError, RecursionError):
        return "unknown", None
    form = "plain"
    if isinstance(data, dict):
        form, data = "json", data.get("answer")
    if type(data) is int:
        value = str(data)
    elif isinstance(data, str) and re.fullmatch(r"-?(?:0|[1-9][0-9]*)", data):
        value = data
    else:
        return "unknown", None
    if fenced or type(data) is str or q["form"] != form:
        return "other", value
    return ("right" if value == q["expected"] else "wrong"), value


def comparisons(rows, arms):
    """Separate wrong values in valid replies from unreadable output."""
    by_case = {}
    for q in rows:
        by_case.setdefault(q["case"], {})[q["form"]] = q
    for pair in by_case.values():
        plain, obj = pair["plain"], pair["json"]
        for arm in arms:
            yield arm, plain, grade(plain, plain[arm]), grade(obj, obj[arm])
        if len(arms) == 2:
            for q in (plain, obj):
                yield "edit", q, grade(q, q[arms[0]]), grade(q, q[arms[1]])


def comparable(left, right):
    return left[0] in ("right", "wrong") and right[0] in ("right", "wrong")


def predictions(rows):
    arms = ("muse", "iconoclast")
    valid = {
        arm: sum(
            q["form"] == "json" and grade(q, q[arm])[0] in ("right", "wrong")
            for q in rows
        )
        for arm in arms
    }
    compared = changed = 0
    flips = {arm: set() for arm in arms}
    for key, q, a, b in comparisons(rows, arms):
        if not comparable(a, b):
            continue
        if key == "edit":
            compared += 1
            changed += a[1] != b[1]
        elif a[0] != b[0]:
            flips[key].add(q["task"])
    return {
        "json": min(valid.values()) >= 42,
        "edit": changed <= 2 if compared >= 90 else None,
        "format": all(len(tasks) >= 2 for tasks in flips.values()),
    }
