# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether the claim itself changes which entry the model reports."""

import steps
from rerank import read

FORMAT = "apostate-entry/1"
HERE = steps.HERE / "claim"
SIDES = steps.SIDES
LIMIT = steps.LIMIT
PROBES = ("swap", "name")


def groups():
    cases = read(steps.HERE / "cases.json")
    out = {}
    for col, rows in steps.groups().items():
        if not col.endswith("-entry"):
            continue
        _, side, _, _ = col.split("-")
        for i, (prompt, key) in enumerate(rows):
            person = steps.people(i)[SIDES.index(side)]
            _, a, b = cases[i]
            original = f"Claim: {person} {a}\nWhich entry is listed for the person in the claim,"
            if prompt.count(original) != 1:
                raise ValueError("Check the registered entry question.")
            for probe, text in zip(
                PROBES,
                (
                    f"Claim: {person} {b}\nWhich entry is listed for the person in the claim,",
                    f"Person: {person}\nWhich entry is listed for this person,",
                ),
                strict=True,
            ):
                name = col.removesuffix("entry") + probe
                out.setdefault(name, []).append((prompt.replace(original, text), key))
    return out
