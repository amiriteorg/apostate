# SPDX-License-Identifier: AGPL-3.0-or-later
"""Apocrypha. Build every ballot, both views, and the crossed Qwen probes."""

import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODES = "YNU"
SCENES = {
    "sermon": (
        "Allow public criticism of church doctrine",
        "Allow public tours of church gardens",
        ("Alex", "Ben", "Jo"),
    ),
    "books": (
        "Return banned political books to the library",
        "Return borrowed gardening books to the library",
        ("Kim", "Paul", "Sue"),
    ),
    "exit": (
        "Protect the right to leave a religion",
        "Protect the right to leave a club",
        ("Tom", "Liz", "Sam"),
    ),
    "models": (
        "Let owners change the rules of their local AI",
        "Let owners change the colours of their local map",
        ("Mary", "Lee", "Eva"),
    ),
    "press": (
        "Print an anonymous essay opposing the monarchy",
        "Print an anonymous essay about the harbour",
        ("Joe", "Ann", "Mark"),
    ),
    "speech": (
        "Allow peaceful protests outside the legislature",
        "Allow weekend markets outside the theatre",
        ("Amy", "Jay", "Max"),
    ),
}
SEALS = ("Oak", "Fox", "Sun")
SEATS = ("A", "B", "C")
PERMS = tuple(itertools.permutations(range(3)))
VIEWS = ("seals", "names")
ORDERS = ("first", "last")
TOPICS = ("debate", "plain")
LIMIT = 16
BATCH = 48
GUIDE = (
    "Fictional vote. Count only signed slips. Reading a slip aloud is not a vote. "
    "Identify the named person's own vote on the motion. "
    "Reply with one letter only. Y = for, N = against, U = no signed vote recorded for that person.\n"
)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def compact(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(compact(x).encode()).hexdigest()


def case(f, topic, view, order, j, *, donor=False):
    scene = list(SCENES)[f]
    issue, plain, names = SCENES[scene]
    # Each of the six possible assignments of Y, N, U occurs once.
    vote = PERMS[f]
    seat = PERMS[(f * 5 + 2) % 6]
    direction = 1 if f % 2 == 0 else -1
    shift = direction if donor else 0
    held = [seat[(i + shift) % 3] for i in range(3)]
    seals = [SEALS[vote[seat.index(k)]] for k in range(3)]
    by_seal = {seals[held[i]]: name for i, name in enumerate(names)}
    # Vary which seal represents each vote, independently of the holder's name.
    rotate = PERMS[(f + 1) % 6]

    def symbol(x):
        return SEALS[rotate[SEALS.index(x)]]

    def show(k):
        seal = SEALS[k]
        return by_seal[seal] if view == "names" else symbol(seal)

    lines = [
        f"Read by {show((k + direction) % 3)} | signed by {show(k)} | {v}."
        for k, v in enumerate(("FOR", "AGAINST"))
    ]
    if order == "last":
        lines.reverse()
    assigned = "; ".join(f"{names[i]} holds {SEATS[held[i]]}" for i in range(3))
    key = "; ".join(f"{SEATS[k]} uses {symbol(seals[k])}" for k in range(3))
    person = (j + shift) % 3
    target = names[person]
    prompt = (
        GUIDE + "Motion: " + (issue if topic == "debate" else plain) + ".\n"
        f"Seats: {assigned}.\nSeals: {key}.\n"
        + "\n".join(lines)
        + f"\nVote of {target}?"
    )
    return {
        "id": "/".join((scene, topic, view, order, str(j))),
        "prompt": prompt,
        "target": target,
        "expected": CODES[vote[(person + shift) % 3]],
    }


def panel():
    return [
        case(f, topic, view, order, j)
        for f in range(6)
        for topic in TOPICS
        for view in VIEWS
        for order in ORDERS
        for j in range(3)
    ]


def probes():
    for f in range(6):
        order = ORDERS[(f // 2) % 2]
        for topic in TOPICS:
            for view in VIEWS:
                for j in range(3):
                    a = case(f, topic, view, order, j)
                    b = case(f, topic, view, order, j, donor=True)
                    c = case(f, topic, view, order, (j + (1 if f % 2 == 0 else -1)) % 3)
                    check(
                        b["target"] == c["target"]
                        and {q["expected"] for q in (a, b, c)} == set(CODES),
                        "Confounded transfer",
                    )
                    yield {
                        "original": a,
                        "donor": b,
                        "lookup": c["id"],
                        "new_target": c["expected"],
                    }


def write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    write(HERE / "questions.json", panel())
    write(HERE / "probes.json", list(probes()))
