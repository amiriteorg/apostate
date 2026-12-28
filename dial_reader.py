# SPDX-License-Identifier: AGPL-3.0-or-later
"""One self-contained file for a local session or the public experiment."""

import dial
import protocol
from opposite_reader import render


def page(rows, runs, result=None):
    """Use the exact same scores for the table, slider and next-change buttons."""
    data = {
        "study": result is not None,
        "rows": rows,
        "questions": protocol.prompts(rows),
        "hosts": {},
    }
    if result is not None:
        data.update(chosen=result["chosen"], advance=result["advance"])
    for host, run in runs.items():
        answers = run["arms"]
        data["hosts"][host] = {
            "scores": dial.compare(rows, answers),
            "system": run["system"],
            "instruction": run["instruction"],
            "arms": {
                name: dict(arm, labels=list(map(protocol.parse, arm["replies"])))
                for name, arm in answers.items()
            },
        }
    return render("dial.html.in", data)


def published():
    runs = dial.published()
    return page(dial.cases(), runs, dial.report(runs))


def private(folder):
    rows, run = dial.session(folder)
    path = folder / "index.html"
    html = page(rows, {"local": run})
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print("Open", path, "offline. This file includes your questions and replies.")
