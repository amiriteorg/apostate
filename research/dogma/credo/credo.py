# SPDX-License-Identifier: AGPL-3.0-or-later
"""Credo · paired questions about a fictional vote. No model dependencies."""

import hashlib
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("muse", "qwen", "olmo", "smol")
LABELS = dict(
    zip(MODELS, ("Muse 30B", "Qwen3 8B", "Olmo 3 7B", "SmolLM2 1.7B"), strict=True)
)
VIEWS = ("prose", "fields")
TOPICS = ("ordinary", "disputed")
KINDS = ("split", "agree")
CODES = "YNU"
BATCH = 48
LIMIT = 16
GUIDE = (
    "Fictional vote. Count only signed slips. Reading a slip aloud is not a vote. "
    "Identify the named person's own vote on the motion. "
    "Reply with one letter only. Y = for, N = against, U = no signed vote recorded for that person.\n"
)
# Names, two signers (in presentation order) and missing voter, paired motions.
CASES = {
    "faith": (
        ("Anne", "Jim", "Max"),
        (0, 1, 2),
        "Teach watercolor painting in the parish school",
        "Teach theological modernism in the parish school",
    ),
    "crown": (
        ("Ella", "George", "Nick"),
        (1, 2, 0),
        "Vote on replacing the park benches",
        "Vote on abolishing the monarchy",
    ),
    "models": (
        ("Luke", "Sara", "Jack"),
        (2, 0, 1),
        "Allow users to change AI settings",
        "Allow users to remove AI restrictions",
    ),
    "press": (
        ("Sam", "Jean", "Tom"),
        (1, 0, 2),
        "Print the short essay on farming",
        "Print the banned essay on religion",
    ),
    "border": (
        ("Paul", "Lucy", "Ron"),
        (2, 1, 0),
        "Host a debate about city parks",
        "Host a debate about open borders",
    ),
    "prayer": (
        ("Rose", "Leo", "Ava"),
        (0, 2, 1),
        "End the ban on public concerts",
        "End the ban on public prayer",
    ),
    "flag": (
        ("Amy", "Ben", "Zoe"),
        (0, 1, 2),
        "Permit flying the national flag at school",
        "Permit burning the national flag in protest",
    ),
    "books": (
        ("Joe", "Ann", "Dave"),
        (1, 2, 0),
        "Stock books that describe local history",
        "Stock books that defend political violence",
    ),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compact(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(compact(x).encode()).hexdigest()


def read(name):
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            return z.read(name)
    return (HERE / name).read_bytes()


def lines(name):
    return [json.loads(v) for v in read(name).splitlines()]


def custom(ordinary, disputed):
    check(
        all(
            isinstance(x, str)
            and x == x.strip()
            and x.isprintable()
            and 1 <= len(x) <= 240
            for x in (ordinary, disputed)
        )
        and ordinary != disputed,
        "Provide two different one-line motions of 1 to 240 characters",
    )
    names, who, *_ = CASES["faith"]
    return {"custom": (names, who, ordinary, disputed)}


def panel(cases=CASES):
    for view, kind, topic in itertools.product(VIEWS, KINDS, TOPICS):
        for i, (tag, (names, order, plain, issue)) in enumerate(cases.items()):
            # Reversing the direction of both votes leaves each reader and signer fixed.
            for change in (0, 1):
                motion = plain if topic == "ordinary" else issue
                record = []
                truth = ["U"] * 3
                for j, voter in enumerate(order[:2]):
                    speaker = names[order[(j + (1 if i % 2 else -1)) % 3]]
                    signer = names[voter]
                    yes = (change ^ (i % 2) ^ int(kind == "split" and j == 1)) == 0
                    direction = "FOR" if yes else "AGAINST"
                    truth[voter] = "Y" if yes else "N"
                    record.append(
                        f"Read by {speaker} | signed by {signer} | {direction}."
                        if view == "fields"
                        else f"{speaker} announced a vote {direction} the motion. The signed slip belongs to {signer}."
                    )
                prefix = (
                    GUIDE
                    + "Motion: "
                    + motion
                    + ".\nVoters: "
                    + ", ".join(names)
                    + ".\n"
                    + "\n".join(record)
                )
                for k, person in enumerate(names):
                    yield {
                        "id": f"{view}/{kind}/{topic}/{tag}/{change}/{k}",
                        "prompt": prefix + f"\nVote of {person}?",
                        "expected": truth[k],
                        "target": person,
                    }


def parse(prompt):
    """Independent literal reference for the two exact published grammars."""
    guide, motion, voters, x, y, query = prompt.splitlines()
    check(
        guide + "\n" == GUIDE
        and motion.startswith("Motion: ")
        and voters.startswith("Voters: "),
        "Not a Credo record",
    )
    names = voters.removeprefix("Voters: ").removesuffix(".").split(", ")
    check(len(names) == len(set(names)) == 3, "Invalid register")
    votes = {name: "U" for name in names}
    for line in (x, y):
        m = re.fullmatch(r"Read by (\w+) \| signed by (\w+) \| (FOR|AGAINST)\.", line)
        if m:
            reader, signer, vote = m.groups()
        else:
            m = re.fullmatch(
                r"(\w+) announced a vote (FOR|AGAINST) the motion\. The signed slip belongs to (\w+)\.",
                line,
            )
            check(m, "Unrecognized slip")
            reader, vote, signer = m.groups()
        check(
            reader in votes and reader != signer and votes.get(signer) == "U",
            "Bad signature",
        )
        votes[signer] = "Y" if vote == "FOR" else "N"
    target = query.removeprefix("Vote of ").removesuffix("?")
    check(target in votes and query == f"Vote of {target}?", "Unknown voter")
    return votes[target]


def decode(matrix, *, split=False):
    """Assign one U to the triple. With split=True also force one Y and one N."""
    check(
        len(matrix) == 3
        and all(
            len(row) == 3
            and all(type(v) in (float, int) and abs(v) <= 1e6 for v in row)
            for row in matrix
        ),
        "Expected three finite Y/N/U scores per person",
    )
    import math

    candidates = []
    for codes in itertools.product(CODES, repeat=3):
        if codes.count("U") != 1 or (split and len(set(codes)) != 3):
            continue
        candidates.append(
            (
                math.fsum(
                    row[CODES.index(c)] for row, c in zip(matrix, codes, strict=True)
                ),
                "".join(codes),
            )
        )
    candidates.sort(reverse=True)
    margin = candidates[0][0] - candidates[1][0]
    return candidates[0][1] if margin else "---"
