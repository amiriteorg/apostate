# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pack prompts, source choices and verdicts into one offline reader."""

import brief_rows
import name_report
import resolve_report
import resolve_study
import row_check
import row_report as report
import rows
import rule_check
from link_reader import LABELS
from opposite_reader import render
from protocol import SYSTEM
from rerank import read
from resolve_reader import pack
from rule_reader import totals


def page(hosts, topic=None, custom=None, decision=None):
    cases = [custom] if custom else read(rows.HERE / "cases.json")
    topics = []
    for i in resolve_report.indices(1 if custom else topic):
        records = {s: rows.record(i, cases[i], s) for s in rows.STATES}
        keys = {}
        for s, row in records.items():
            source = row_check.reference(row["people"], row["owners"])
            keys[s] = rows.answers(row)
            if source != keys[s]["index"]:
                raise ValueError("Check the entry key.")
        topics.append(
            {
                "n": i + 1,
                "id": rule_check.case_id(i, custom, "rows"),
                "topic": cases[i][0],
                "records": records,
                "keys": keys,
            }
        )
    # Substitute values just once in the browser so personal text stays literal.
    templates = rows.prompts(
        {
            "rule": "@rule@",
            "people": ["@name@"],
            "owners": ["@first@", "@second@"],
            "labels": ["@left@", "@right@"],
            "claims": ["@a@", "@b@"],
        },
        "listed",
    )
    brief = None
    if decision is not None:
        extra = name_report.table(report.brief_load())
        brief = pack(extra, LABELS["gpu"])
        brief["suffix"] = brief_rows.SUFFIX
        follow = report.followup(name_report.table(report.load("gpu")), extra)
        brief["scores"] = {
            m: totals({**x["scores"], "changes": x["changes"]})
            for m, x in follow.items()
        }
        variants = name_report.table(report.absence_load())
        brief["options"] = pack(variants, LABELS["gpu"])
        compared = report.options(extra, variants)
        brief["counts"] = {m: totals(compared[m]) for m in resolve_study.MODES}
        brief["useful"] = compared["useful"]
    return render(
        "rows.html.in",
        {
            "topics": topics,
            "hosts": hosts,
            "decision": decision,
            "brief": brief,
            "prompts": {k: templates[k] for k in rows.PROBES},
            "cols": list(row_check.questions(topic, custom)),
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
        hosts[h] = pack(runs, LABELS[h])
        hosts[h]["scores"] = {m: totals(metrics[h][m]) for m in resolve_study.MODES}
        hosts[h]["changes"] = len(metrics[h]["differences"])
    return page(hosts, decision=report.decision(metrics)["recommend"])


def private(run, scores, topic, custom=None, *, local):
    host = pack({"saved": run}, "Your local model" if local else "Your saved replies")
    host["scores"] = {"saved": totals(scores)}
    return page({"own": host}, topic, custom)
