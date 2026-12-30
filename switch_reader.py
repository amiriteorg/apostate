# SPDX-License-Identifier: AGPL-3.0-or-later
"""One offline view of the questions, replies, controls and first-token preview."""

import letters
import pairs
import switch as study
import switch_report as report
from letter_reader import totals
from opposite_reader import render
from order_reader import LABELS
from protocol import SYSTEM
from rerank import read
from research.switch.lift import verify as followup
from resolve_reader import pack


def lost_checks(host, lost):
    rows = followup.keys()
    grid = followup.raw(host, rows)["runs"]
    details = []
    for tag in lost:
        _, num, k = tag.split("-", 2)
        i = int(num) - 1
        question, expected = rows[k][i]
        reply = grid["lift"][k][i]["text"]
        details.append([tag, question, expected, reply])
    return details


def page(runs, scores, preview, lift):
    checks = {
        k: v
        for k, v in study.groups().items()
        if not k.startswith(("line-", "person-"))
    }
    hosts = {}
    for h, v in runs.items():
        hosts[h] = {
            **pack(v, LABELS[h]),
            "totals": totals(scores[h]["scores"]),
            "changes": scores[h]["changes"],
            "restoration": scores[h]["restoration"],
            "recovered": scores[h]["scores"]["edit"]["folded"]["recovered"],
            "followup": totals(lift[h]),
            "losses": lost_checks(h, lift[h]["changes"]["lift"]["checks"]["lost"]),
        }
    cases = []
    for i, names in enumerate(read(study.HERE / "cases.json")):
        cases.append(
            {
                "queries": [pairs.query(names, i, q) for q in range(4)],
                "layouts": [
                    [pairs.layout(names, i, s, r) for r in range(2)] for s in range(2)
                ],
            }
        )
    return render(
        "switch.html.in",
        {
            "hosts": hosts,
            "recommended": {k: v["recommend"] for k, v in scores["decision"].items()},
            "system": SYSTEM,
            "cases": cases,
            "checks": checks,
            "header": pairs.HEADER,
            "ask": pairs.ASK,
            "endings": {o: letters.ask("", "plain", o) for o in pairs.ORDERS},
            "preview": {
                k: [[r["original"], r["edit"], r["random"], r["other"]] for r in rows]
                for k, rows in preview["scores"].items()
            },
            "misses": totals(scores["preview"]),
            "narrow": lift["narrow"],
            "practical": lift["recommend"],
        },
    )


def published():
    return page(
        {h: report.load(h)["runs"] for h in report.HOSTS},
        report.report(),
        read(study.HERE / "preview.json"),
        followup.report(),
    )
