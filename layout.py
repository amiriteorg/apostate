# SPDX-License-Identifier: AGPL-3.0-or-later
"""Change one separator between two entries, then check a separate competing task."""

import cross

HERE = cross.HERE.parent / "layout"
FORMAT = "apostate-layout/1"
SEPARATORS = {"lines": "\n", "space": " ", "blank": "\n\n"}
TASK = "Please make one index entry for each of the two campers in the photos. Include both names in each entry."
NOTE = "The album has one index entry for each of the two campers in the photos. Each entry includes both names."
CAMP = {"document": TASK, "note": NOTE, "removed": ""}
WORDS = ("local", "common")
CELLS = tuple(f"{k}-{w}" for k in (*SEPARATORS, *CAMP) for w in WORDS)
NEW = tuple(c for c in CELLS if c not in cross.CELLS)


def baseline(cell):
    if cell not in CELLS:
        raise ValueError("Unknown combination.")
    kind, word = cell.split("-")
    return ("lines-" if kind in SEPARATORS else "document-") + word


def groups(cell):
    source = baseline(cell)
    kind = cell.split("-")[0]
    groups = cross.groups(source)
    if kind in CAMP:
        groups = {k: v for k, v in groups.items() if k.startswith("doc-1-")}
    if cell == source:
        return groups
    for batch in groups.values():
        for r in batch:
            if not r["edit"]:
                continue
            body, q = r["prompt"].rsplit("\n", 1)
            if kind in SEPARATORS:
                if body.count("\n2. ") != 1:
                    raise ValueError("Missing or repeated second entry.")
                body = body.replace("\n2. ", SEPARATORS[kind] + "2. ")
            else:
                if not body.startswith(TASK + " "):
                    raise ValueError("The camp task changed.")
                body = (CAMP[kind] + " " + body.removeprefix(TASK + " ")).lstrip()
            r["prompt"] = r["simple"] = body + "\n" + q
    return groups


def collect(folder, device, out, only, resume):
    cross.collect(
        folder,
        device,
        out,
        only,
        resume,
        directory=HERE,
        protocol=FORMAT,
        variants=NEW,
        build=groups,
    )


if __name__ == "__main__":
    cross.main(collect, NEW, __doc__)
