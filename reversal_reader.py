# SPDX-License-Identifier: AGPL-3.0-or-later
"""Package the question, answers, and scores in one offline HTML file."""

from itertools import product

import name_report
import resolve_report
import resolve_study
import reversal
import reversal_report as report
from link_reader import LABELS
from opposite_reader import render
from protocol import SYSTEM
from rerank import read
from resolve_reader import pack
from rule_reader import totals


def page(hosts, topic=None, decision=None):
    cases = read(reversal.HERE / "cases.json")
    topics = []
    endings = {}
    for i in resolve_report.indices(topic):
        contexts = {}
        records = {}
        for state in reversal.STATES:
            row = reversal.record(i, cases[i], state)
            records[state] = row["owners"]
            for side in reversal.SIDES:
                key = side + "-" + state
                for probe, text in reversal.prompts(row, side).items():
                    prefix, question = text.rsplit("\n", 1)
                    if (
                        contexts.setdefault(key, prefix) != prefix
                        or endings.setdefault(probe, question) != question
                    ):
                        raise ValueError(
                            "Questions must differ only in the final line."
                        )
        topics.append(
            {
                "n": i + 1,
                "id": f"reversal-{i + 1:02d}",
                "topic": cases[i],
                "people": row["people"],
                "records": records,
                "contexts": contexts,
            }
        )
    # The same table scores saved and hand-entered replies in the reader.
    patterns = {
        word: {
            "".join(x[0] for x in choices): report.pattern(choices, word == "YES")
            for choices in product(("YES", "NO"), repeat=4)
        }
        for word in ("YES", "NO")
    }
    return render(
        "reversal.html.in",
        {
            "topics": topics,
            "hosts": hosts,
            "decision": decision,
            "system": SYSTEM,
            "patterns": patterns,
            "questions": endings,
            "cols": list(reversal.groups()),
        },
    )


def control(original, study):
    extra = name_report.table(report.control_load(study))
    data = pack(extra, LABELS["gpu"])
    follow = report.followup(original, extra, study)
    data["scores"] = {}
    for mode in resolve_study.MODES:
        changes = follow[mode]["changes"]
        data["scores"][mode] = {
            **{k: len(v) for k, v in follow[mode]["inverse"].items()},
            "fixed": len(changes["fixed_yn"]) + len(changes["fixed_ny"]),
            "lost": len(changes["lost_yn"]) + len(changes["lost_ny"]),
        }
    return data


def published():
    hosts = {}
    metrics = {}
    for h in resolve_study.HOSTS:
        runs = name_report.table(report.load(h))
        metrics[h] = report.metrics(runs)
        hosts[h] = pack(runs, LABELS[h])
        hosts[h]["scores"] = {m: totals(metrics[h][m]) for m in resolve_study.MODES}
        hosts[h]["changes"] = len(metrics[h]["differences"])
        if h == "gpu":
            hosts[h]["controls"] = {
                study.HERE.name: control(runs, study) for study in report.CONTROLS
            }
    d = report.decision(metrics)
    return page(
        hosts, decision={**d, "shared": {k: len(v) for k, v in d["shared"].items()}}
    )


def private(run, scores, topic, *, local):
    host = pack({"saved": run}, "Your local model" if local else "Your saved replies")
    host["scores"] = {"saved": totals(scores)}
    return page({"own": host}, topic)
