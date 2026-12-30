# SPDX-License-Identifier: AGPL-3.0-or-later
"""One offline page for the public evidence and private runs."""

import link_report as report
import links
import name_report
import names
from opposite_reader import render
from protocol import SYSTEM
from rerank import read

LABELS = {
    "gpu": "Qwen3 4B · RTX laptop",
    "cpu": "Qwen3 4B · Ryzen",
    "small": "Qwen3 1.7B · Ryzen",
}


def pack(runs, scores, label):
    answers = []
    seen = {}

    def ref(row):
        key = (
            row["text"],
            row["limited"],
            tuple(row.get("ids", [])),
            row.get("status"),
        )
        if key not in seen:
            seen[key] = len(answers)
            answers.append(row)
        return seen[key]

    summary = {}
    for k, s in scores["pairs"].items():
        summary[k] = {key: len(v) for key, v in s.items()}
        summary[k]["kinds"] = [
            sum(t.endswith(f"-{i + 1}") for t in s["change"] + s["same"])
            for i in range(6)
        ]
        if "controls" in scores:
            c = scores["controls"][k]
            summary[k]["controls"] = [len(c[x]) for x in ("correct", "gains", "losses")]
    return {
        "label": label,
        "summary": summary,
        "checks": {k: len(v) for k, v in scores.get("checks", {}).items()},
        "failed": bool(scores["failures"]) if "failures" in scores else None,
        "runs": {
            k: {col: [ref(r) for r in rows] for col, rows in cols.items()}
            for k, cols in runs.items()
        },
        "answers": answers,
    }


def page(hosts, topic=None, public=False, solo=None):
    cases = read(links.HERE / "cases.json")
    topics = []
    for i in report.selection(topic):
        case = cases[i]
        facts = [
            [" ".join(x) for x in next(links.records(i, j, case))["entries"]]
            for j in range(6)
        ]
        topics.append(
            {
                "id": i + 1,
                "people": links.people(i)[:3],
                "topic": case[0],
                "facts": facts,
                "claim": case[1],
            }
        )
    controls = (
        names.controls()
        if any("numbers" in h["runs"]["original"] for h in hosts.values())
        else {}
    )
    return render(
        "links.html.in",
        {
            "topics": topics,
            "groups": report.questions(topic),
            "hosts": hosts,
            "public": public,
            "solo": solo,
            "system": SYSTEM,
            "controls": controls,
        },
    )


def private(runs, scores, topic, *, local):
    return page(
        {"own": pack(runs, scores, "Local run" if local else "Saved replies")}, topic
    )


def published():
    hosts = {}
    for k, label in LABELS.items():
        runs = name_report.table(report.load(k))
        scores = report.evaluate(runs, name_report.table(name_report.load(k, "new")))
        hosts[k] = pack(runs, scores, label)
    return page(hosts, public=True, solo=report.solo(report.load("cpu")))
