# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare one and two calls on everyday OR questions and their paraphrases."""

import everyday_report as report
import everyday_study as study
import study_cli
from opposite_reader import render


def breakdown(cases, scores):
    """Keep the original numbers on both sides when comparing the same record."""
    keys = {}
    for i, c in enumerate(cases):
        for j, key in enumerate(c["keys"], 1):
            keys[f"{i // 2 + 1}-{c['form']}-{j}"] = key
    result = {}
    for m in report.METHODS:
        s = scores[m]
        correct = set(s["correct"])
        ids = [n for n in keys if "-literal-" in n]
        reworded = [n.replace("literal", "reworded") for n in ids]
        a = [n in correct for n in ids]
        b = [n in correct for n in reworded]
        result[m] = {
            **{k: len(v) for k, v in s.items()},
            "literal": sum(a),
            "reworded": sum(b),
            "lost": sum(x and not y for x, y in zip(a, b, strict=True)),
            "gained": sum(y and not x for x, y in zip(a, b, strict=True)),
            "neither": sum(keys[n] == ["NO", "NO"] for n in correct),
            "both": sum(keys[n] == ["YES", "YES"] for n in correct),
        }
    return result


def pack(cases, rows, data=None):
    rows = list(rows)
    scores = report.summarize(cases, rows, data)
    cells = []
    table = {}
    for row in rows:
        for j in range(4):
            replies = row[j::4]
            refs = []
            for r in replies:
                key = (r["text"], r.get("status") or ("cutoff" if r["limited"] else ""))
                refs.append(table.setdefault(key, len(table)))
            predictions = report.judgments(replies)
            cells.append(
                {"raw": refs, "answers": [predictions[m] for m in report.METHODS]}
            )
    return scores, {
        "counts": breakdown(cases, scores),
        "costs": scores["costs"],
        "changes": {k: len(v) for k, v in scores["flips"].items()},
        "misses": len(scores["misses"]) if data else None,
        "replies": list(table),
        "cells": cells,
    }


def page(cases, runs, passed=None, transfer=None):
    return render(
        "everyday.html.in",
        {
            "runs": runs,
            "passed": passed,
            "transfer": transfer,
            "system": study.runner.SYSTEM,
            "views": study.VIEWS,
            "cases": [
                {
                    **c,
                    "questions": [
                        study.question(c, 0, v).split("\n", 1)[1] for v in study.VIEWS
                    ],
                }
                for c in cases
            ],
        },
    )


def host_data(h, data):
    from research.everyday.verify import individual, short

    scores, run = pack(study.examples(), report.base.pairs(data, study.ARMS), data)
    if h != "small":
        extra = study.read(study.HERE / f"short-{h}.json")
        summary = short(data, extra)
        run["short"] = {
            **{k: len(v) if isinstance(v, list) else v for k, v in summary.items()},
            "results": extra["results"],
        }
        run["single"] = {}
        run["diffs"] = {}
        for m in report.METHODS[2:]:
            records = study.read(study.HERE / f"{m}-{h}.json")
            checked, diff = individual(h, data, m, records)
            run["single"][m] = checked
            run["diffs"][m] = diff
    return scores, run


def published():
    archive = {h: host_data(h, data) for h, data in report.load().items()}
    keep = all(report.passes(archive[h][0]) for h in ("cpu", "gpu"))
    transfer = all(report.transfers(archive[h][0]) for h in ("cpu", "gpu"))
    return page(
        study.examples(), {h: r for h, (_, r) in archive.items()}, keep, transfer
    )


def private(cases, host, rows, *, data=None, settings=None):
    scores, run = pack(cases, rows, data)
    return scores, page(cases, {host: run})


def main(argv=None):
    return study_cli.run(
        argv, __doc__, report, private, study.LIMIT, batch_size=24, save_scores=True
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
