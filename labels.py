# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether answers follow their values using local weights or saved replies."""

import labels_report as report
import labels_study as study
import study_cli
from opposite_reader import render
from rerank import read


def live(host):
    """Keep the extra calls made individually separate from the registered batches."""
    from research.labels.verify import serial

    data = read(study.HERE / f"serial-{host}.json")
    decisions, changed = serial(host, data)
    return {
        "changed": changed,
        "decisions": decisions,
        "replies": {
            i: [c["reply"]["text"] for c in row["calls"]]
            for i, row in data["records"].items()
        },
    }


def compact(scores, rows):
    """Keep the two answers in value order beside the original reply."""
    items = {}
    for n, row in enumerate(rows, 1):
        for j, k in enumerate("ABC"):
            ident = f"{n}-{k}"
            item = scores["items"][ident]
            items[ident] = {
                "target": item["target"],
                "key": item["key"],
                "views": {
                    v: [
                        r["text"],
                        r.get("status") or ("cut" if r["limited"] else ""),
                        item["words"][v],
                    ]
                    for v, r in zip(study.VIEWS, row[j::3], strict=True)
                },
            }
    return {**scores, "items": items}


def page(cases, hosts, *, decision=None, serial=None):
    """All six prompts share one template. Store the common text once."""
    sample = {
        "fact": "{value}",
        "options": {"A": ["<first>", "<second>"]},
        "claim": "<claim>",
    }
    prompt = study.question(sample, "plain", "A")
    body, plain = prompt.rsplit("\n", 1)
    return render(
        "labels.html.in",
        {
            "cases": cases,
            "hosts": hosts,
            "views": study.VIEWS,
            "system": study.runner.SYSTEM,
            "body": body,
            "plain": plain,
            "label": cases[0].get("instruction", study.INSTRUCTION),
            "decision": decision,
            "serial": serial or {},
        },
    )


def published():
    from research.labels.verify import pilot

    data = report.load()
    summary = report.report(data)
    hosts = {
        h: compact(summary["hosts"][h], report.base.pairs(d, study.ARMS))
        for h, d in data.items()
    }
    alternate = read(study.HERE / "without-x.json")
    rows = list(report.base.pairs(alternate, study.ARMS))
    scores = report.summary(alternate["cases"], rows, alternate)
    if scores != pilot(alternate):
        raise ValueError(
            "The wording follow-up disagrees with the independent recount."
        )
    hosts["pilot"] = {
        **compact(scores, rows),
        "instruction": alternate["cases"][0]["instruction"],
    }
    return page(
        study.examples(),
        hosts,
        decision=summary["decision"],
        serial={h: live(h) for h in ("cpu", "small")},
    )


def private(cases, host, rows, *, data=None, settings=None):
    scores = report.summary(cases, rows, data)
    return scores, page(cases, {host: compact(scores, rows)})


def main(argv=None):
    return study_cli.run(
        argv, __doc__, report, private, study.LIMIT, instruction=study.instruct
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
