# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rephrase only the inverse question, holding the list and answer order fixed."""

import reversal

HERE = reversal.HERE / "someone"
FORMAT = "apostate-someone/1"
LIMIT = reversal.LIMIT
SIDES = reversal.SIDES


def rephrase(text):
    return text.replace("belong to another person?", "belong to someone else?")


def groups():
    return {
        col: [(rephrase(q), key) for q, key in calls]
        for col, calls in reversal.groups().items()
        if col.startswith("another")
    }
