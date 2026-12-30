# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test partial records. Add --brief for the one-word follow-up or --report for both published studies. Use --exact FILE for literal labels without a model. Set exclusive to false per row for multiple labels."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import partial_or
import roster_brief as brief
import roster_report as report
import roster_study as study
import study_cli
from opposite_reader import render


def brief_examples():
    for item in report.examples():
        yield {
            **item,
            "id": item["id"].replace("roster-", "roster-brief-", 1),
            "protocol": brief.SCHEMA,
            "prompt": item["prompt"] + brief.SUFFIX,
        }


def imported(path):
    return report.base.read_rows(path, list(brief_examples()), len(study.examples()))


def scores(data):
    return report.summarize(study.examples(), report.base.pairs(data, study.ARMS), data)


def full_report():
    return {
        "original": report.report(),
        "brief": {h: scores(d) for h, d in brief.load().items()},
    }


def pack(cases, rows, data=None):
    rows = list(rows)
    metrics = report.summarize(cases, rows, data)
    cells = []
    table = {}
    for c, row in zip(cases, rows, strict=True):
        for j in range(8):
            replies = row[j::8]
            raw = []
            for r in replies:
                label = r.get("status") or ("cutoff" if r["limited"] else "")
                raw.append(table.setdefault((r["text"], label), len(table)))
            answers = report.judge(study.record(c, j), replies)
            cells.append({"raw": raw, "answers": [answers[m] for m in report.METHODS]})
    counts = {m: {k: len(v) for k, v in metrics[m].items()} for m in report.METHODS}
    return metrics, {
        "cells": cells,
        "replies": list(table),
        "counts": counts,
        "costs": metrics["costs"],
        "misses": len(metrics["misses"]) if data else None,
    }


def page(cases, runs, passed=None):
    return render(
        "roster.html.in",
        {
            "cases": cases,
            # Share Python's full case folding with the browser for names such as Weiß.
            "fold": {
                c: c.casefold()
                for c in map(chr, range(sys.maxunicode + 1))
                if c.lower() != c.casefold()
            },
            "runs": runs,
            "passed": passed,
            "suffix": brief.SUFFIX,
            "system": study.runner.SYSTEM,
            "template": partial_or.prompt("##RECORD##", "##CLAIM##"),
            "records": [study.record(c, j) for c in cases for j in range(8)],
            "keys": [study.key(c, j) for c in cases for j in range(8)],
        },
    )


def private(cases, host, rows, *, data=None, settings=None, mode="original"):
    metrics, run = pack(cases, rows, data)
    return metrics, page(cases, {host: {mode: run}})


def published():
    from research.roster.verify import individual, load

    runs = {}
    passed = {m: True for m in report.METHODS[1:]}
    for mode, archive in (("original", report.load()), ("brief", brief.load())):
        for host, data in archive.items():
            metrics, run = pack(
                study.examples(), report.base.pairs(data, study.ARMS), data
            )
            runs.setdefault(host, {})[mode] = run
            if mode == "original" and host != "small":
                run["sample"] = {}
                for m, ok in passed.items():
                    passed[m] = ok and report.passes(metrics, m)
                    checked, diff = individual(data, m, load(m + "-" + host))
                    run["sample"][m] = {"pairs": checked, "diffs": diff}
    return page(study.examples(), runs, passed)


def exact(row):
    """Each label is exclusive unless the structured record explicitly permits several."""
    if not row or not isinstance(row, dict):
        raise ValueError("Provide a structured record.")
    row = row.copy()
    exclusive = row.pop("exclusive", True)
    if type(exclusive) is not bool:
        raise ValueError("exclusive must be true or false.")
    aliases = {}
    if "aliases" in row:
        pairs = row.pop("aliases")
        if not isinstance(pairs, list):
            raise ValueError("Provide pairs of equivalent names.")
        for pair in pairs:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(map(partial_or.line, pair))
            ):
                raise ValueError("Each alias pair needs two names.")
            a, b = (n.casefold() for n in pair)
            if a == b or a in aliases or b in aliases:
                raise ValueError("Use each name in just one alias pair.")
            aliases[a] = aliases[b] = a
    partial_or.roster(row, allow_repeated=not exclusive)

    def identity(name):
        key = name.casefold()
        return aliases.get(key, key)

    listed = {}
    for name, value in row["entries"]:
        key = identity(name)
        if exclusive and key in listed:
            raise ValueError("List each person once across both names.")
        listed.setdefault(key, set()).add(value)
    parts = {}
    for side in partial_or.SIDES:
        name, label = row[side]
        actual = listed.get(identity(name), set())
        if label in actual:
            parts[side] = "YES"
        elif exclusive and actual:
            parts[side] = "NO"
        else:
            parts[side] = "UNKNOWN"
    return {**parts, "answer": partial_or.combine(*parts.values())}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == "--exact":
        with Path(args[1]).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    print(json.dumps(exact(json.loads(line))))
        return 0
    if args == ["--report"]:
        print(json.dumps(full_report(), indent=2))
        return 0
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--brief", action="store_true")
    options, rest = parser.parse_known_args(args)
    source = report
    mode = "original"
    if options.brief:
        mode = "brief"
        alternative = SimpleNamespace(
            examples=study.examples,
            validate=study.validate,
            ARMS=study.ARMS,
            questions=brief.questions,
            run=brief.run,
        )
        source = SimpleNamespace(study=alternative, imported=imported, base=report.base)

    def reader(*args, **kwargs):
        return private(*args, mode=mode, **kwargs)

    return study_cli.run(
        rest, __doc__, source, reader, study.LIMIT, batch_size=24, save_scores=True
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
