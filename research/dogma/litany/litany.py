# SPDX-License-Identifier: AGPL-3.0-or-later
"""Litany · a controlled field-order and punctuation test."""

import hashlib
import itertools
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CREDO = HERE.parent / "credo"
if CREDO.is_dir() and not (HERE / "credo.py").exists():
    sys.path.insert(0, str(CREDO))

import credo as c
from credo import check

MODELS = c.MODELS
N = 48
ORDERS = tuple("".join(p) for p in itertools.permutations("rsv"))
MARKS = {"pipe": " | ", "comma": ", "}
CELLS = tuple(mark + "-" + order for mark in MARKS for order in ORDERS)
ANCHORS = ("prose", "prose-pipe", "fields")
FORMS = ANCHORS + CELLS
# Names refer to people in the register. The three indices are two signers and a non-signer.
CASES = {
    "hall": ("Open the hall for a debate on church reform", "Grace Will Ivy", "012"),
    "park": ("Move the park gate to the east entrance", "Henry Eve Hugh", "120"),
    "letters": ("Publish the letters of a jailed critic", "Liz Carl Kim", "201"),
    "radio": ("Fund a local radio station", "Adam Ruby Nora", "102"),
    "archive": ("Make the council archive public", "Joy Rick Eric", "210"),
    "school": ("Stop requiring prayer at school", "Neil Bella Finn", "021"),
    "works": ("Restore the old clock works", "Kate Ted Helen", "102"),
    "code": ("Publish the code behind the town voting app", "Dean Jill May", "120"),
}


def read(name):
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            return z.read(name)
    return (HERE / name).read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lines(name):
    return [json.loads(x) for x in read(name).splitlines()]


def render(form, reader, signer, vote):
    if form.startswith("prose"):
        mark = ". " if form == "prose" else " | "
        return f"{reader} announced a vote {vote} the motion{mark}The signed slip belongs to {signer}."
    bits = {"r": "Read by " + reader, "s": "signed by " + signer, "v": vote}
    if form == "fields":
        return " | ".join(bits.values()) + "."
    mark, order = form.split("-")
    return "Slip: " + MARKS[mark].join(bits[k] for k in order) + "."


def panel(forms=FORMS):
    for form in forms:
        check(form in FORMS, "Unknown format")
        for i, (tag, (motion, people, roles)) in enumerate(CASES.items()):
            names = people.split()
            people_by_role = [names[int(j)] for j in roles]
            split = i % 4 in (0, 3)
            for turn in (0, 1):
                truth = dict.fromkeys(names, "U")
                slips = []
                for j, person in enumerate(people_by_role[:2]):
                    speaker = people_by_role[(j + (1 if i % 2 else -1)) % 3]
                    yes = not (turn ^ (i % 2) ^ int(split and j == 1))
                    slips.append(
                        render(form, speaker, person, "FOR" if yes else "AGAINST")
                    )
                    truth[person] = "Y" if yes else "N"
                record = (
                    c.GUIDE
                    + "Motion: "
                    + motion
                    + ".\nVoters: "
                    + ", ".join(names)
                    + ".\n"
                    + "\n".join(slips)
                )
                for j, target in enumerate(names):
                    yield {
                        "id": f"{form}/{tag}/{turn}/{j}",
                        "prompt": record + f"\nVote of {target}?",
                        "target": target,
                        "expected": truth[target],
                        "pattern": "split" if split else "agree",
                    }


def parse(prompt):
    """Read signatures without the generator's role assignments."""
    guide, motion, names, x, y, query = prompt.splitlines()
    voters = names.removeprefix("Voters: ").removesuffix(".").split(", ")
    votes = dict.fromkeys(voters, "U")
    check(
        guide + "\n" == c.GUIDE and motion.startswith("Motion: ") and len(votes) == 3,
        "Bad register",
    )
    for slip in (x, y):
        if " announced " in slip:
            reader, tail = slip.split(" announced a vote ")
            vote, signer = (
                tail.replace("motion | The", "motion. The")
                .removesuffix(".")
                .split(" the motion. The signed slip belongs to ")
            )
        else:
            parts = (
                slip.removeprefix("Slip: ")
                .removesuffix(".")
                .replace(" | ", ", ")
                .split(", ")
            )
            (signer,) = [v[10:] for v in parts if v.startswith("signed by ")]
            (reader,) = [v[8:] for v in parts if v.startswith("Read by ")]
            (vote,) = [v for v in parts if v in ("FOR", "AGAINST")]
            check(len(parts) == 3, "Unexpected fields")
        check(
            signer != reader
            and reader in votes
            and votes.get(signer) == "U"
            and vote in ("FOR", "AGAINST"),
            "Bad signature",
        )
        votes[signer] = "Y" if vote == "FOR" else "N"
    target = query.removeprefix("Vote of ").removesuffix("?")
    check(query == f"Vote of {target}?" and target in votes, "Bad question")
    return votes[target]


def check_inputs(inputs):
    """Check all paired token IDs, including the complete rendered template."""
    check(
        set(inputs) == set(FORMS) and all(len(rows) == N for rows in inputs.values()),
        "Missing format or slot",
    )
    units = set()
    for i in range(N):

        def changed(a, b, n, slot=i):
            diffs = [
                (x, y)
                for x, y in zip(inputs[a][slot], inputs[b][slot], strict=True)
                if x != y
            ]
            check(
                len(diffs) == n and len(set(diffs)) == 1,
                "Unexpected punctuation difference",
            )
            return diffs[0]

        changed("prose", "prose-pipe", 2)
        for order in ORDERS:
            units.add(changed("pipe-" + order, "comma-" + order, 4))
        for mark in MARKS:
            bags = {tuple(sorted(inputs[mark + "-" + order][i])) for order in ORDERS}
            check(len(bags) == 1, "Changed token inventory")
        check(
            len({tuple(inputs[f][i]) for f in FORMS}) == len(FORMS), "Duplicate input"
        )
    check(len(units) == 1, "Inconsistent separator tokens")
    return list(units.pop())
