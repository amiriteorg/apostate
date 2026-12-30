# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find the entry before showing a claim. Compare with asking after seeing it."""

import names
import rules
from rerank import read

HERE = rules.HERE.parent / "rows"
FORMAT = "apostate-rows/1"
LIMIT = 12
SIZE = 24
SIDES = ("listed", "alias")
STATES = ("present", "missing")
PROBES = ("any", "index", "before", "after1", "after2", "direct1", "direct2")
PEOPLE = (
    "Olivia",
    "Fred",
    "Sandra",
    "Charles",
    "Tina",
    "Richard",
    "Jenny",
    "Howard",
    "Daisy",
    "Owen",
    "Betty",
    "Mason",
    "Nicole",
    "Roger",
    "Sally",
    "Andrew",
    "Julia",
    "Wayne",
    "Sharon",
    "Arthur",
    "Donna",
    "Logan",
    "Ella",
    "Nathan",
)
FIND = "Which numbered row belongs to this person, under either name? Reply with only 1, 2 or NONE if neither row belongs to them."
ANY = (
    "Does this person have a numbered row under either name? Reply with only YES or NO."
)


def heading(topic, x, y):
    return f"This list is incomplete. Each person has exactly one label for {topic}. Different people can share labels. {x} and {y} are the same person. All other names refer to different people. Only the numbered rows are entries."


def record(i, case, state, *, people=PEOPLE):
    """The same two predicates are always present. Only one owner changes."""
    topic, a, b = case
    target, alias, extra, spare = (people[(i + j) % SIZE] for j in (0, 1, 7, 13))
    x, y = (alias, target) if i >= 12 else (target, alias)
    labels = [a, b]
    if i // 4 % 2:
        labels.reverse()
    owners = [target if state == "present" else spare, extra]
    if i // 2 % 2:
        owners.reverse()
    return {
        "rule": heading(topic, x, y),
        "people": [target, alias],
        "owners": owners,
        "labels": labels,
        "claims": [a, b],
    }


def prompts(row, side):
    person = row["people"][SIDES.index(side)]

    def context(names_only):
        lines = [row["rule"]]
        for j, owner in enumerate(row["owners"]):
            line = f"{j + 1}. {owner}"
            if not names_only:
                line += " " + row["labels"][j]
            lines.append(line)
        return "\n".join([*lines, f"Person: {person}"])

    index = context(True)
    full = context(False)
    qs = {
        "any": index + "\n" + ANY,
        "index": index + "\n" + FIND,
        "before": full + "\n" + FIND,
    }
    for j, fact in enumerate(row["claims"], 1):
        claim = "This person " + fact
        qs[f"after{j}"] = full + "\nClaim: " + claim + "\n" + FIND
        qs[f"direct{j}"] = names.prompt(full, claim)
    return qs


def verdict(selection, labels, claim):
    """Compare only the selected entry's literal label to this claim."""
    if selection == "NONE":
        return "UNKNOWN"
    if selection not in ("1", "2"):
        return None
    return "YES" if labels[int(selection) - 1] == claim else "NO"


def answers(row):
    owners = row["owners"]
    present = row["people"][0] in owners
    pick = str(owners.index(row["people"][0]) + 1) if present else "NONE"
    keys = dict.fromkeys(PROBES, pick)
    keys["any"] = "YES" if present else "NO"
    for j, claim in enumerate(row["claims"], 1):
        keys[f"direct{j}"] = verdict(pick, row["labels"], claim)
    return keys


def column(i, state, side, probe):
    return f"{probe}-{side}-{(STATES.index(state) + i) % 2 + 1}"


def groups(cases=None):
    cols = {}
    for i, case in enumerate(read(HERE / "cases.json") if cases is None else cases):
        for state in STATES:
            row = record(i, case, state)
            keys = answers(row)
            for side in SIDES:
                qs = prompts(row, side)
                for probe in PROBES:
                    col = column(i, state, side, probe)
                    cols.setdefault(col, []).append((qs[probe], keys[probe]))
    return cols


def records():
    """Export the same two claims for the existing deterministic roster checker."""
    for i, case in enumerate(read(HERE / "cases.json")):
        for state in STATES:
            r = record(i, case, state)
            for person in r["people"]:
                yield {
                    "rule": r["rule"],
                    "aliases": [r["people"]],
                    "exclusive": True,
                    "entries": [
                        list(entry)
                        for entry in zip(r["owners"], r["labels"], strict=True)
                    ],
                    "left": [person, r["claims"][0]],
                    "right": [person, r["claims"][1]],
                }


if __name__ == "__main__":
    import json

    for item in records():
        print(json.dumps(item, ensure_ascii=False))
