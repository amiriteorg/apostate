# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prepare the two search tests and the independent reading probe for offline use."""

import json

from policy import same_name
from reading import IDS, RULES, verify_reading
from second import cohorts
from study import METHODS, verify

from archive import HERE, compact


def reader():
    study = verify()
    extra = json.loads((HERE / "second.json").read_bytes())
    original, expanded = cohorts()
    people, docs, _ = expanded
    groups = {}
    for key, (names, _, qs) in zip(
        ("first", "second"), (original, expanded), strict=True
    ):
        # On these templates the question always contains one unique full name.
        # This lets the reader test a candidate by comparing the two person IDs.
        if not all(same_name(q["query"], q["line"], names) for q in qs):
            raise ValueError("Check name matching against the question templates.")
        ranks = {
            k: (study["runs"][k]["test"] if key == "first" else extra["runs"][k])
            for k in METHODS
        }
        groups[key] = {"questions": qs, "ranks": ranks, "counts": extra["summary"][key]}
    replies = verify_reading(results=study)
    return {
        "docs": docs,
        "people": [p[0] for p in people],
        "groups": groups,
        "rules": {k: study["summary"][k]["rule"] for k in METHODS},
        "reading": {
            "questions": IDS,
            "rules": RULES,
            "arms": replies["arms"],
            "counts": replies["summary"],
        },
    }


if __name__ == "__main__":
    print(compact(reader()))
