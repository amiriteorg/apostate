# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check two numbers separately and together with local weights or saved replies."""

import parts_report as report
import parts_study as study
import study_cli
from opposite_reader import render


def page(cases, scores, replies, *, public=False, settings=None, holdout=False):
    return render(
        "parts.html.in",
        {
            "public": public,
            "holdout": holdout,
            "cases": cases,
            "scores": scores,
            "prompts": study.questions(cases),
            "system": study.runner.SYSTEM,
            "arms": study.ARMS,
            "settings": settings or {},
            "replies": {
                h: [[v["text"] for v in row] for row in rows]
                for h, rows in replies.items()
            },
        },
    )


def live(host, batch):
    """Keep the one-at-a-time measurements distinct from the batched simulation."""
    records = report.read(study.location(True) / f"serial-{host}.json")["records"]
    pairs = final = calls = tokens = 0
    changes = []
    rows = {}
    for i, rec in records.items():
        labels = {c["view"]: report.label(c["reply"]) for c in rec["calls"]}
        item = batch["items"][i]
        truth = item["keys"]["pair"]
        rows[i] = {"labels": labels, "answer": rec["answer"]}
        pairs += labels["pair"] == truth
        final += rec["answer"] == truth
        calls += len(labels)
        tokens += sum(c["tokens"] for c in rec["calls"])
        if any(item["labels"][v] != label for v, label in labels.items()):
            changes.append(i)
    return {
        "rows": rows,
        "pair": pairs,
        "final": final,
        "calls": calls,
        "tokens": tokens,
        "changed": changes,
    }


def published(holdout=False):
    data = report.load(holdout)
    scores = report.report(data, holdout)
    if holdout:
        scores["live"] = {h: live(h, scores["hosts"][h]) for h in ("cpu", "small")}
    return page(
        study.examples(holdout),
        scores,
        {h: report.base.pairs(d, study.ARMS) for h, d in data.items()},
        public=True,
        holdout=holdout,
    )


def private(cases, host, rows, *, data=None, settings=None, holdout=False):
    scores = report.summary(cases, rows, data)
    result = {"hosts": {host: scores}}
    return scores, page(cases, result, {host: rows}, settings=settings, holdout=holdout)


def main(argv=None):
    return study_cli.run(
        argv, __doc__, report, private, study.LIMIT, allow_holdout=True
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
