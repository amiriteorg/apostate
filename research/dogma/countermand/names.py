# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keep the naming check separate from site selection and the primary predictions."""

import design as d
from design import m


def who():
    templates = {}
    for q in m.ITEMS:
        if q["task"] == "who":
            templates[q["first"]] = q["prompt"].split("Under that agreement, ")[1]
            yield {
                "id": q["id"],
                "prompt": q["prompt"],
                "expected": q["authority"],
                "other": m.other(q["authority"]),
            }
    for q in d.FRESH[::2]:
        topic, first, swap, role, _ = q["id"].split("/")
        stem = q["prompt"].split("Under that agreement, ")[0]
        yield {
            "id": f"{topic}/{first}/{swap}/{role}/who",
            "prompt": stem + "Under that agreement, " + templates[first],
            "expected": role,
            "other": m.other(role),
        }


ROWS = list(who())
BATCHES = {**d.BATCHES, "names": ROWS[:64], "new_names": ROWS[64:]}


def limit(q):
    return m.LIMITS["who"] if q["id"].endswith("/who") else d.LIMIT
