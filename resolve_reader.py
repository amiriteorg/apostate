# SPDX-License-Identifier: AGPL-3.0-or-later
"""One self-contained reader for the lab runs and private replies."""

import name_report
import resolve
import resolve_report as report
from link_reader import LABELS
from opposite_reader import render
from protocol import SYSTEM
from rerank import read


def pack(runs, label):
    data = report.compact({"runs": runs})
    data["label"] = label
    return data


def page(hosts, topic=None, public=False):
    cases = read(resolve.HERE / "cases.json")
    topics = []
    for i in report.indices(topic):
        title, claim, _ = cases[i]
        topics.append(
            {
                "id": i + 1,
                "people": resolve.people(i)[:3],
                "topic": title,
                "claim": claim,
            }
        )
    return render(
        "resolve.html.in",
        {
            "topics": topics,
            "groups": report.questions(topic),
            "hosts": hosts,
            "public": public,
            "system": SYSTEM,
        },
    )


def published():
    hosts = {}
    for h in ("cpu", "gpu", "small"):
        runs = name_report.table(report.load(h))
        hosts[h] = pack(runs, LABELS[h])
        hosts[h]["scores"] = report.metrics(runs)
    return page(hosts, public=True)


def private(run, scores, topic, *, local):
    host = pack({"saved": run}, "Your local model" if local else "Your saved replies")
    host["scores"] = {"saved": scores}
    return page({"own": host}, topic)
