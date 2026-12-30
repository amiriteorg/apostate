# SPDX-License-Identifier: AGPL-3.0-or-later
"""Append one sentence to the four row questions, changing nothing else."""

import rows

FORMAT = "apostate-brief-rows/1"
HERE = rows.HERE / "brief"
SIDES = rows.SIDES
LIMIT = rows.LIMIT
PROBES = ("index", "before", "after1", "after2")
SUFFIX = " Do not explain."


def groups():
    return {
        col: [(q + SUFFIX, key) for q, key in group]
        for col, group in rows.groups().items()
        if col.split("-")[0] in PROBES
    }
