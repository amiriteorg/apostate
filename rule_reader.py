# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained rule comparison from public runs or private replies."""

import name_report
import names
import resolve_report
import resolve_study
import rule_check
import rule_report as report
import rules
from link_reader import LABELS
from opposite_reader import render
from protocol import SYSTEM
from rerank import read
from resolve_reader import pack


def topic_data(i, case, custom, study=rules):
    people = study.people(i)

    def row(state, version):
        return rules.record(i, case, state, version, participants=people)

    first = study.VERSIONS[0]
    return {
        "n": i + 1,
        "id": rule_check.case_id(i, custom, study.HERE.name),
        "title": case[0],
        "people": people[:2],
        "claim": case[1],
        "rules": {v: row("match", v)["rule"] for v in study.VERSIONS},
        "facts": {
            s: " ".join(" ".join(e) for e in row(s, first)["entries"])
            for s in study.STATES
        },
        "identity": row("match", first)["rule"].split("except for this pair. ")[-1],
    }


def totals(scores):
    return {
        k: (
            {field: len(items) for field, items in val.items()}
            if isinstance(val, dict)
            else len(val)
        )
        for k, val in scores.items()
    }


def page(hosts, topic=None, custom=None, decision=None):
    cases = [custom] if custom else read(rules.HERE / "cases.json")
    indices = resolve_report.indices(1 if custom else topic)
    return render(
        "rules.html.in",
        {
            "topics": [topic_data(i, cases[i], custom) for i in indices],
            "personal": bool(custom),
            "hosts": hosts,
            "decision": decision,
            "system": SYSTEM,
            "cols": list(rule_check.questions(topic, custom)),
            "reference": report.reference() if decision is not None else None,
            "template": names.prompt("@record@", "@claim@"),
            "keys": {
                s: [rules.expected(v, s) for v in ("one", "more")] for s in rules.STATES
            },
        },
    )


def published():
    hosts = {}
    metrics = {}
    for h in resolve_study.HOSTS:
        runs = name_report.table(report.load(h))
        metrics[h] = report.metrics(runs)
        hosts[h] = pack(runs, LABELS[h])
        hosts[h]["scores"] = {m: totals(metrics[h][m]) for m in resolve_study.MODES}
        hosts[h]["changes"] = len(metrics[h]["differences"])
    return page(hosts, decision=report.decision(metrics)["recommend"])


def private(run, scores, topic, custom=None, *, local):
    host = pack({"saved": run}, "Your local model" if local else "Your saved replies")
    host["scores"] = {"saved": totals(scores)}
    return page({"own": host}, topic, custom)
