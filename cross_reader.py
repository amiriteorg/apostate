# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained reader with a shared dictionary for repeated text and tokens."""

import cross
import cross_report as report
from opposite_reader import render
from order_reader import LABELS
from rerank import read
from resolve_reader import pack


def machine(host):
    runs = {}
    for cell in cross.CELLS:
        data = report.load(host, cell)
        for arm in cross.ARMS:
            runs[cell + "/" + arm] = data["runs"][arm]
    return pack(runs, LABELS[host])


def page(hosts):
    # Most prompts share the same record or question, including whole controls.
    records = []
    questions = {}
    lines = cross.groups("lines-common")
    for col, group in cross.groups("document-local").items():
        for i, r in enumerate(group):
            body, q = r["prompt"].rsplit("\n", 1) if r["edit"] else (r["prompt"], "")
            short, p = (
                lines[col][i]["prompt"].rsplit("\n", 1) if r["edit"] else ("", "")
            )
            record = (body, short)
            if record not in records:
                records.append(record)
            questions[r["id"]] = [col, i, records.index(record), q, p, r["expected"]]
    return render(
        "cross.html.in",
        {
            "hosts": hosts,
            "records": records,
            "questions": questions,
            "headings": cross.HEADINGS,
            "titles": [r["title"] for r in read(cross.scope.HERE / "documents.json")],
            "system": cross.scope.SYSTEM,
        },
    )


def published():
    return page({h: machine(h) for h in report.base.HOSTS})
