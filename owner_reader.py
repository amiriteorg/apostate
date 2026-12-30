# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pack prompts, source choices and verdicts into one offline reader."""

import name_report
import owner_check
import owner_report as report
import owners
import resolve_report
import resolve_study
import row_check
import rule_check
from link_reader import LABELS
from opposite_reader import render
from protocol import SYSTEM
from rerank import read
from resolve_reader import pack
from rule_reader import totals


def page(hosts, topic=None, custom=None, decision=None):
    cases = [custom] if custom else read(owners.HERE / "cases.json")
    topics = []
    for i in resolve_report.indices(1 if custom else topic):
        records = {s: owners.record(i, cases[i], s) for s in owners.STATES}
        keys = {}
        for s, row in records.items():
            source = row_check.reference(row["people"], row["owners"])
            keys[s] = owners.answers(row)
            if source != keys[s]["index"]:
                raise ValueError("Check the entry key.")
        topics.append(
            {
                "n": i + 1,
                "id": rule_check.case_id(i, custom, "owners"),
                "topic": cases[i][0],
                "records": records,
                "keys": keys,
            }
        )
    # Substitute values just once in the browser so personal text stays literal.
    templates = owners.prompts(
        {
            "rule": "@rule@",
            "people": ["@name@"],
            "owners": ["@first@", "@second@"],
            "labels": ["@left@", "@right@"],
            "claims": ["@a@", "@b@"],
        },
        "listed",
    )
    return render(
        "owners.html.in",
        {
            "topics": topics,
            "hosts": hosts,
            "decision": decision,
            "prompts": {k: templates[k] for k in owners.PROBES},
            "cols": list(owner_check.questions(topic, custom)),
            "system": SYSTEM,
            "personal": bool(custom),
        },
    )


def published():
    hosts = {}
    metrics = {}
    for h in resolve_study.HOSTS:
        runs = name_report.table(report.load(h))
        metrics[h] = report.metrics(runs)
        if h == "gpu":
            original = runs
        hosts[h] = pack(runs, LABELS[h])
        hosts[h]["scores"] = {m: totals(metrics[h][m]) for m in resolve_study.MODES}
        hosts[h]["changes"] = len(metrics[h]["differences"])
    control = name_report.table(report.visible_load())
    laptop = hosts["gpu"]
    laptop["control"] = pack(control, LABELS["gpu"])
    follow = report.followup(original, control)
    laptop["control"]["scores"] = {m: totals(follow[m]) for m in resolve_study.MODES}
    laptop["control"]["improved"] = follow["improved"]
    return page(hosts, decision=report.decision(metrics))


def private(run, scores, topic, custom=None, *, local):
    host = pack({"saved": run}, "Your local model" if local else "Your saved replies")
    host["scores"] = {"saved": totals(scores)}
    return page({"own": host}, topic, custom)
