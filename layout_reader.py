# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pack text and replies for offline inspection, including the original controls."""

import cross
import layout
import layout_report as report
from opposite_reader import render
from order_reader import LABELS
from rerank import read
from resolve_reader import pack


def machine(host):
    runs = {}
    for cell in layout.CELLS:
        data = report.load(host, cell)
        for arm in cross.ARMS:
            runs[cell + "/" + arm] = {
                k: data["runs"][arm][k] for k in layout.groups(cell)
            }
    return pack(runs, LABELS[host])


def page(hosts):
    records = []
    questions = {}
    for cell in layout.CELLS:
        for col, batch in layout.groups(cell).items():
            for i, r in enumerate(batch):
                entry = questions.setdefault(r["id"], [col, i, {}, {}, r["expected"]])
                kind, word = cell.split("-")
                body, q = (
                    r["prompt"].rsplit("\n", 1) if r["edit"] else (r["prompt"], "")
                )
                if body not in records:
                    records.append(body)
                entry[2][kind] = records.index(body)
                entry[3][word] = q
    return render(
        "layout.html.in",
        {
            "hosts": hosts,
            "questions": questions,
            "records": records,
            "system": cross.scope.SYSTEM,
            "example": read(layout.HERE / "example.json"),
        },
    )


def published():
    return page({h: machine(h) for h in report.base.HOSTS})
