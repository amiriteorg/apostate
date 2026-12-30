# SPDX-License-Identifier: AGPL-3.0-or-later
"""Self-contained reader for the public study and private replies."""

import locate as study
import locate_report as report
from letter_reader import totals
from opposite_reader import render
from order_reader import LABELS
from protocol import SYSTEM
from resolve_reader import pack


def host(grid, scores, label):
    return {**pack({"batch": grid}, label), "summary": totals(scores)}


def page(hosts, records=None, *, public=False):
    # Intern whole lines to keep the exact registered prompts in one small file.
    lines = {}
    prompts = {}
    for col, group in study.groups(records).items():
        prompts[col] = [
            [lines.setdefault(line, len(lines)) for line in q.split("\n")]
            for q, _ in group
        ]
    cases = study.cases() if records is None else records
    sample = study.case(("OWNER", "ALIAS", "NEW", "OTHER"))
    manual = dict(study.prompts(sample, 0))
    return render(
        "locate.html.in",
        {
            "hosts": hosts,
            "public": public,
            "system": SYSTEM,
            "cases": cases,
            "ids": [report.case_id(records, i) for i in range(len(cases))],
            "prompts": prompts,
            "lines": list(lines),
            "manual": [
                [
                    manual[k][0]
                    for k in (f"copy-{v}", f"same-{v}-yn", f"direct-{v}-this-yn")
                ]
                for v in (0, 1)
            ],
        },
    )


def published():
    scores = report.report()
    return page(
        {
            h: host(report.load(h)["runs"]["batch"], scores[h], LABELS[h])
            for h in report.HOSTS
        },
        public=True,
    )


def private(grid, scores, records=None):
    return page({"own": host(grid, scores, "Your replies")}, records)
