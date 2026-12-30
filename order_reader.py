# SPDX-License-Identifier: AGPL-3.0-or-later
"""Package the order test, audit and personal results in one offline page."""

import name_report
import order_case
import order_report as report
import order_study as study
import reversal
from opposite_reader import render
from protocol import SYSTEM
from rerank import read
from resolve_reader import pack

LABELS = {
    "gpu": "Qwen3 4B · RTX 5070 Ti",
    "cpu": "Qwen3 4B · Ryzen",
    "smol": "SmolLM2 1.7B · Ryzen",
}


def questions():
    """Only store shared prompt text once, including the exact label order."""
    cases = read(study.HERE / "cases.json")
    topics = []
    endings = {}
    for i, topic in enumerate(cases["topics"]):
        contexts = {}
        records = {}
        for state in study.STATES:
            row = reversal.record(i, topic, state, cases["people"])
            records[state] = row["owners"]
            for side in study.SIDES:
                for probe, text in reversal.prompts(row, side).items():
                    start, end = text.rsplit("\n", 1)
                    if (
                        contexts.setdefault(side + "-" + state, start) != start
                        or endings.setdefault(probe, end) != end
                    ):
                        raise ValueError("Unexpected change to the shared text.")
        topics.append(
            {
                "name": topic,
                "people": row["people"],
                "records": records,
                "contexts": contexts,
            }
        )
    return {
        "system": SYSTEM,
        "topics": topics,
        "endings": endings,
        "columns": list(study.evaluation()),
        "checks": study.checks(),
    }


def totals(s):
    return {k: len(v) for k, v in s.items() if k not in ("patterns", "questions")} | {
        "perfect": len(s["patterns"]["correct"]),
        "wrong": len(s["patterns"]["wrong"]),
        "no": len(s["patterns"]["no"]),
        "yes": len(s["patterns"]["yes"]),
    }


def page(hosts, decision=None, case=None):
    return render(
        "order.html.in",
        {**questions(), "hosts": hosts, "decision": decision, "case": case},
    )


def published():
    scores = report.report()
    hosts = {}
    for h in report.HOSTS:
        v = scores[h]
        host = pack(name_report.table(report.load(h)), LABELS[h])
        host.update(
            scores={k: totals(s) for k, s in v["scores"].items()},
            gates=v["gates"],
            changes={k: len(t) for k, t in v["changes"]["project"].items()},
            recovery=len(v["recovery"]),
        )
        hosts[h] = host
    extra = name_report.table(read(order_case.HERE / "smol.json"))["batch"]
    case = pack({"batch": extra}, LABELS["smol"])
    case["counts"] = {
        k: {
            rule: {metric: len(ids) for metric, ids in values.items()}
            for rule, values in scores["case"][k].items()
        }
        for k in ("upper", "title", "lower")
    }
    title, lower = (scores["case"][k]["folded"] for k in ("title", "lower"))
    case["both_valid"] = len(
        (set(title["yes"]) | set(title["no"])) & (set(lower["yes"]) | set(lower["no"]))
    )
    case["flips"] = scores["case"]["flips"]
    case["validity"] = len(scores["case"]["validity"])
    return page(hosts, scores["decision"], case)


def private(run, scores):
    host = pack({"saved": run}, "Your replies")
    host["scores"] = {"saved": totals(scores)}
    return page({"own": host})
