# SPDX-License-Identifier: AGPL-3.0-or-later
"""One offline page for the registered runs and a reader for private answers."""

import letters
import pairs as study
import pairs_report as report
from letter_reader import totals
from opposite_reader import render
from order_reader import LABELS
from protocol import SYSTEM
from resolve_reader import pack


def host(grid, scores, label):
    return {
        **pack({"batch": grid}, label),
        "summary": totals(scores["exact"]),
        "folded": totals(scores["folded"]),
    }


def page(hosts, sample, *, public=False):
    data = []
    for i, case_id, names in sample.cases:
        data.append(
            {
                "id": case_id,
                "names": names,
                "questions": [study.query(names, i, q) for q in range(4)],
                "layouts": [
                    [study.layout(names, i, slot, reverse) for reverse in (0, 1)]
                    for slot in (0, 1)
                ],
            }
        )
    return render(
        "pairs.html.in",
        {
            "hosts": hosts,
            "public": public,
            "system": SYSTEM,
            "cases": data,
            "columns": list(sample.groups),
            "numbers": list(sample.questions),
            "header": study.HEADER,
            "ask": study.ASK,
            "endings": {o: letters.ask("", "plain", o) for o in study.ORDERS},
        },
    )


def published():
    scores = report.report()
    return page(
        {
            h: host(report.load(h)["runs"]["batch"], scores[h], LABELS[h])
            for h in report.HOSTS
        },
        report.Sample(),
        public=True,
    )


def private(grid, scores, sample):
    return page({"own": host(grid, scores, "Your replies")}, sample)
