# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained reader with a six-prompt scratchpad."""

import letter_report as report
import letters as study
from opposite_reader import render
from order_reader import LABELS
from protocol import SYSTEM
from rerank import read
from resolve_reader import pack


def totals(values):
    if isinstance(values, list):
        return len(values)
    if isinstance(values, dict):
        return {k: totals(v) for k, v in values.items()}
    return values


def host(runs, scores, label):
    return {**pack(runs, label), "summary": totals(scores)}


def page(hosts, question=None, decision=None):
    return render(
        "letters.html.in",
        {
            "hosts": hosts,
            "public": decision is not None,
            "decision": decision,
            "personal": question is not None,
            "topics": read(study.HERE / "cases.json")["topics"]
            if question is None
            else ["Your question"],
            "questions": study.questions()
            if question is None
            else {"ask": [[question, None]]},
            "system": SYSTEM,
            "endings": {
                f"{c}-{o}": study.ask("", c, o)
                for c in study.CODES
                for o in study.ORDERS
            },
        },
    )


def published():
    scores = report.report()
    return page(
        {h: host(report.load(h)["runs"], scores[h], LABELS[h]) for h in report.HOSTS},
        decision=scores["decision"],
    )


def private(runs, scores):
    return page({"own": host(runs, scores, "Your replies")})


def personal(question, grid):
    runs = {
        k: {col: v for col, v in grid.items() if ("-plain-" in col) == (k == "plain")}
        for k in ("original", "plain")
    }
    return page({"own": pack(runs, "Your replies")}, question=question)
