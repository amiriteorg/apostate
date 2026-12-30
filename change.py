# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether a model updates one answer and keeps the other correct."""

import re

import change_report as report
import change_study as study
import study_cli
from opposite_reader import render


def replies(rows):
    return [
        [
            [
                r["text"],
                r.get("status") or ("cutoff" if r["limited"] else ""),
                report.parse(r),
            ]
            for r in row
        ]
        for row in rows
    ]


def punctuation(cases, rows):
    """Separate sensitivity check only. Never change official or manual scores."""
    relaxed = [
        [dict(r, text=re.sub(r"\b([AB]):", r"\1 ", r["text"])) for r in row]
        for row in rows
    ]
    s = report.score(cases, relaxed)
    return {k: len(s[k]) for k in ("invalid", "correct", "update", "complete")}


def record(cases, rows, data=None, second=None):
    rows = list(rows)
    scores = report.summarize(cases, rows, data)
    result = {
        "original": replies(rows),
        "punctuation": {"original": punctuation(cases, rows)},
    }
    if second is not None:
        scores["edited"] = report.score(cases, second)
        scores["changes"] = report.compare(scores["original"], scores["edited"])
    if data and "edited" in data["runs"]:
        second = list(report.pairs(data, "edited"))
    if second is not None:
        result["edited"] = replies(second)
        result["punctuation"]["edited"] = punctuation(cases, second)
    return scores, {"scores": scores, **result}


def page(cases, runs, passed=None):
    return render(
        "change.html.in",
        {
            "runs": runs,
            "passed": passed,
            "arms": study.ARMS,
            "edges": study.EDGES,
            "system": study.SYSTEM,
            "instruction": study.INSTRUCTION,
            "cases": [
                {
                    "claim": study.claim(c),
                    "values": [study.values(c, k) for k in study.ARMS],
                    "notes": [
                        [study.note(c, n) for n in study.values(c, k)]
                        for k in study.ARMS
                    ],
                    "keys": [report.target(c, k) for k in study.ARMS],
                }
                for c in cases
            ],
        },
    )


def published():
    from research.change.verify import SELECTED, padding, single

    cases = study.examples()
    runs = {}
    for h, data in report.load().items():
        _, runs[h] = record(cases, report.pairs(data), data)
        if h != "small":
            extra = study.read(study.HERE / f"single-{h}.json")
            single(h, data, extra)
            check = padding(h, data, extra, study.read(study.HERE / f"pad-{h}.json"))
            runs[h]["pad"] = {
                n: {
                    "arm": row["arm"],
                    **{k: report.parse(row[k]) for k in ("original", "edited")},
                }
                for n, row in check.items()
            }
            runs[h]["single"] = {
                n: {"original": a, "edited": b}
                for n, a, b in zip(
                    SELECTED,
                    replies(report.pairs(extra)),
                    replies(report.pairs(extra, "edited")),
                    strict=True,
                )
            }
    return page(
        cases, runs, all(report.passes(runs[h]["scores"]) for h in ("cpu", "gpu"))
    )


def private(cases, host, rows, *, data=None, settings=None, second=None):
    scores, run = record(cases, rows, data, second)
    return scores, page(cases, {host: run})


def main(argv=None):
    return study_cli.run(
        argv, __doc__, report, private, study.LIMIT, compare=True, batch_size=24
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
