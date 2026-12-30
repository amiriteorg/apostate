# SPDX-License-Identifier: AGPL-3.0-or-later
"""Package the two-question experiment as one offline page."""

import name_report
import resolve_report
import resolve_study
import step_check
import step_report as report
import steps
from link_reader import LABELS
from opposite_reader import render
from protocol import SYSTEM
from rerank import read
from resolve_reader import pack
from rule_reader import topic_data, totals


def page(hosts, topic=None, custom=None, decision=None):
    cases = [custom] if custom else read(steps.HERE / "cases.json")
    topics = []
    for i in resolve_report.indices(1 if custom else topic):
        t = topic_data(i, cases[i], custom, steps)
        t["options"] = steps.options(i, cases[i])
        t["choice"] = steps.choice(i)
        t["keys"] = {
            f"{state}-{v}": steps.answers(i, state, v)
            for state in steps.STATES
            for v in steps.VERSIONS
        }
        topics.append(t)
    follow = None
    if decision is not None:
        follow = pack(name_report.table(report.claim_load()), LABELS["gpu"])
    return render(
        "steps.html.in",
        {
            "topics": topics,
            "personal": bool(custom),
            "hosts": hosts,
            "follow": follow,
            "decision": decision,
            "cols": list(step_check.questions(topic, custom)),
            "system": SYSTEM,
            "prompts": steps.prompts("@record@", "@claim@", ("@a@", "@b@")),
            "decisions": {
                f"{r}-{e}-{c}": steps.decide(r, e, c)
                for r in ("YES", "NO")
                for e in ("A", "B", "NONE")
                for c in ("A", "B")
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
