# SPDX-License-Identifier: AGPL-3.0-or-later
"""Show only the row under review. Retain the question and original number."""

import owners

HERE = owners.HERE / "visible"
FORMAT = "apostate-visible/1"
LIMIT = owners.LIMIT
SIDES = owners.SIDES
PROBES = ("check1", "check2")


def alone(question, probe):
    if probe not in PROBES:
        raise ValueError("Choose check1 or check2.")
    lines = question.split("\n")
    del lines[2 if probe == "check1" else 1]
    return "\n".join(lines)


def groups():
    return {
        col: [(alone(prompt, col.split("-")[0]), key) for prompt, key in calls]
        for col, calls in owners.groups().items()
        if col.split("-")[0] in PROBES
    }
