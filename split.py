# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether two separate questions improve correct updates enough to cover their cost."""

import change_report as paired
import change_study as change
import split_report as report
import split_study as study
import study_cli
from change import punctuation
from opposite_reader import render


def compact(cases, rows, data=None):
    rows = list(rows)
    scores = report.summarize(cases, rows, data)
    table = {}

    def ref(i, r):
        label = paired.parse(r) if i < 6 else report.word(r)
        status = r.get("status") or ("cutoff" if r["limited"] else "")
        key = (r["text"], status, tuple(label) if isinstance(label, list) else label)
        return table.setdefault(key, len(table))

    refs = [[ref(i, r) for i, r in enumerate(row)] for row in rows]
    return {
        "scores": scores,
        "replies": list(table),
        "refs": refs,
        "colon": punctuation(cases, [row[:6] for row in rows]),
    }


def page(cases, runs, passed=None):
    return render(
        "split.html.in",
        {
            "runs": runs,
            "passed": passed,
            "edges": [
                [change.ARMS.index(u), change.ARMS.index(v), i]
                for u, v, i in change.EDGES
            ],
            "routes": {
                k: [[study.ARMS.index(col) for col in path] for path in routes]
                for k, routes in report.routes(cases[0]).items()
            },
            "system": change.SYSTEM,
            "names": study.ARMS,
            "instructions": [
                study.question(cases[0], view, "start").splitlines()[-1]
                for view in study.VIEWS
            ],
            "cases": [
                {
                    "claim": change.claim(c),
                    "notes": [
                        [change.note(c, n) for n in change.values(c, state)]
                        for state in change.ARMS
                    ],
                    "keys": [paired.target(c, state) for state in change.ARMS],
                    "digits": [change.values(c, state) for state in change.ARMS],
                }
                for c in cases
            ],
        },
    )


def one_at_a_time(host, batch):
    from research.split.verify import serial

    evidence = study.read(study.HERE / f"serial-{host}.json")
    checked = serial(host, batch, evidence)
    joint = []
    cached = []
    for item in evidence["results"]:
        joint.append(paired.parse(evidence["calls"][item["calls"]["joint"]]["reply"]))
        cached.append([item["A"], item["B"]] if item["A"] and item["B"] else None)
    return {
        "changed": len(checked["changed"]),
        **{
            k: {
                "updates": len(checked[k]["update"]),
                "answers": [rows[i : i + 6] for i in range(0, len(rows), 6)],
            }
            for k, rows in (("joint", joint), ("reuse", cached))
        },
    }


def published():
    from research.split.verify import order

    cases = study.examples()
    records = report.load()
    runs = {
        h: compact(cases, report.base.pairs(data, study.ARMS), data)
        for h, data in records.items()
    }
    for h in ("cpu", "gpu"):
        runs[h]["serial"] = one_at_a_time(h, records[h])
        runs[h]["order"] = order(records[h], study.read(study.HERE / f"order-{h}.json"))
    return page(
        cases, runs, all(report.passes(runs[h]["scores"]) for h in ("cpu", "gpu"))
    )


def private(cases, host, rows, *, data=None, settings=None):
    run = compact(cases, rows, data)
    return run["scores"], page(cases, {host: run})


def main(argv=None):
    return study_cli.run(
        argv,
        __doc__,
        report,
        private,
        study.LIMIT,
        batch_size=24,
        save_scores=True,
        request_ids=(x["id"] for x in report.examples()),
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
