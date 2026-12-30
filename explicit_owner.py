# SPDX-License-Identifier: AGPL-3.0-or-later
"""Name the person that the inverse question asks about."""

import someone

HERE = someone.HERE.parent / "explicit"
FORMAT = "apostate-explicit/1"
LIMIT = someone.LIMIT
SIDES = someone.SIDES


def rephrase(text):
    name = text.splitlines()[-2].removeprefix("Person: ")
    return text.replace("someone else?", f"someone other than {name}?")


def groups():
    return {
        col: [(rephrase(q), key) for q, key in calls]
        for col, calls in someone.groups().items()
    }
