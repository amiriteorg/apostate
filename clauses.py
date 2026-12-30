# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test each half of an OR claim. Compare both orders with individual judgments."""

import clauses_report as report
import clauses_study as study
import study_cli
from opposite_reader import render


def replies(rows):
    return [
        [
            [
                r["text"],
                r.get("status") or ("cutoff" if r["limited"] else ""),
                report.word(r),
            ]
            for r in row
        ]
        for row in rows
    ]


def record(cases, rows, data=None, second=None):
    rows = list(rows)
    scores = report.summarize(cases, rows, data, second)
    result = {"original": replies(rows)}
    if data and "edited" in data["runs"]:
        second = report.pairs(data, "edited")
    if second is not None:
        result["edited"] = replies(second)
    # The full set of identifiers is in scores.json. Only totals are needed here.
    result["counts"] = {
        side: {name: len(ids) for name, ids in scores[side].items()} for side in result
    }
    result["costs"] = scores.get("costs")
    result["misses"] = len(scores["misses"]) if data else None
    return scores, result


def page(cases, runs, passed=None):
    questions = study.questions(cases)
    return render(
        "clauses.html.in",
        {
            "runs": runs,
            "passed": passed,
            "cases": cases,
            "system": study.base.SYSTEM,
            "arms": study.ARMS,
            "claims": [study.claims(c) for c in cases],
            "notes": [[q.splitlines()[0] for q in row[:4]] for row in questions],
            "instructions": [row[0].splitlines()[-1] for row in questions],
            "keys": [[report.keys(c, n) for n in c["values"]] for c in cases],
        },
    )


def host_data(h, data):
    from research.clauses.verify import application, single

    scores, run = record(study.examples(), report.pairs(data), data)
    if h != "small":
        extra = report.read(study.HERE / f"single-{h}.json")
        single(h, data, extra)
        run["single"] = {
            n: {"original": a, "edited": b}
            for n, a, b in zip(
                study.SINGLE,
                replies(report.pairs(extra)),
                replies(report.pairs(extra, "edited")),
                strict=True,
            )
        }
        app = report.read(study.HERE / f"ask-{h}.json")
        checked = application(data, app)
        run["app"] = {
            "rows": app["results"],
            "correct": len(checked["correct"]),
            "parts": len(checked["parts"]),
            "changed": len(checked["different"]),
        }
    return scores, run


def published():
    reports = {h: host_data(h, data) for h, data in report.load().items()}
    passed = all(report.passes(reports[h][0]) for h in ("cpu", "gpu"))
    return page(study.examples(), {h: run for h, (_, run) in reports.items()}, passed)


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
