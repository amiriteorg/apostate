# SPDX-License-Identifier: AGPL-3.0-or-later
"""Package both formats and a small offline request editor in one page."""

import json

import scope
import scope_reference as ref
import scope_report as report
from letter_reader import totals
from opposite_reader import render
from order_reader import LABELS
from rerank import read
from resolve_reader import pack


def published():
    data = report.report()
    hosts = {}
    for h in report.HOSTS:
        hosts[h] = {"label": LABELS[h]}
        for key, study, score in (
            ("new", scope, data[h]),
            ("old", ref, data["reference"][h]),
        ):
            hosts[h][key] = {
                **pack(report.load(h, study)["runs"], LABELS[h]),
                "totals": {
                    arm: {**totals(v), "templates": v["templates"]}
                    for arm, v in score["scores"].items()
                },
                "changes": score["changes"],
            }
    records = []
    rows = {}
    old = ref.groups()
    for col, batch in scope.groups().items():
        for i, r in enumerate(batch):
            body, q = r["prompt"].rsplit("\n", 1) if r["edit"] else ("", r["prompt"])
            simple = r["simple"].removeprefix(body + "\n") if r["edit"] else q
            two = old[col][i]["prompt"] if r["edit"] else ""
            if body not in records:
                records.append(body)
            rows[r["id"]] = [col, i, records.index(body), q, simple, two, r["expected"]]
    return render(
        "scope.html.in",
        {
            "hosts": hosts,
            "rows": rows,
            "records": records,
            "titles": [v["title"] for v in read(scope.HERE / "documents.json")],
            "example": [
                json.loads(line)
                for line in (scope.HERE / "example.jsonl").read_bytes().splitlines()
            ],
            "system": scope.SYSTEM,
        },
    )
