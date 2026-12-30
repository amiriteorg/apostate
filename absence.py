# SPDX-License-Identifier: AGPL-3.0-or-later
"""Change one token naming the missing option on the laptop."""

import brief_rows

FORMAT = "apostate-absence/1"
HERE = brief_rows.HERE.parent / "absence"
SIDES = brief_rows.SIDES
LIMIT = brief_rows.LIMIT
WORDS = ("NO", "UNKNOWN")


def groups():
    out = {}
    for col, group in brief_rows.groups().items():
        if col.startswith("index-"):
            for word in WORDS:
                name = col.replace("index", word.lower())
                out[name] = [
                    (
                        q.replace("or NONE if", "or " + word + " if"),
                        word if key == "NONE" else key,
                    )
                    for q, key in group
                ]
    return out
