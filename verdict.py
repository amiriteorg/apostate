# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether giving the verdict first changes a local model’s answer."""

import argparse
from pathlib import Path

import verdict_report as report
import verdict_study as study
from compute import Compute
from opinion import validate
from opposite_reader import render
from progress import publish, publish_bytes
from rerank import read


def page(cases, records, public=False):
    scores = (
        report.report(records)
        if public
        else {"hosts": {"local": report.summary(records["local"], cases)}}
    )
    for host, record in records.items():
        stats = scores["hosts"][host]
        stats["replies"] = [[r["text"] for r in row] for row in report.pairs(record)]
        stats["batch"] = record["settings"]["batch_size"]
        stats["limit"] = record["settings"]["max_new_tokens"]
    return render(
        "verdict.html.in",
        {
            "public": public,
            "cases": cases,
            "prompts": study.questions(cases),
            "system": study.SYSTEM,
            "hints": study.HINTS,
            **scores,
        },
    )


def published():
    return page(study.examples(), report.load(), True)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit 3 means at least one control failed. The private report lists the affected rows.",
    )
    p.add_argument("model", type=Path, help="Local Qwen chat checkpoint")
    p.add_argument(
        "--cases",
        type=Path,
        help="JSON list with note, claim and answer. Defaults to the 24 public examples.",
    )
    p.add_argument(
        "--out", type=Path, required=True, help="New private session directory"
    )
    p.add_argument(
        "--resume", action="store_true", help="Continue a saved, incomplete run."
    )
    p.add_argument("--tokens", type=int, default=study.LONG)
    Compute.arguments(p)
    p.set_defaults(batch_size=24)
    a = p.parse_args(argv)
    cases = validate(read(a.cases) if a.cases else study.examples())
    data = study.run(a.model, cases, Compute.parse(a), a.tokens, a.out, a.resume)
    stats = report.summary(data, cases)
    content = page(cases, {"local": data}).encode()
    reader = a.out / "index.html"
    if not (a.resume and reader.exists() and reader.read_bytes() == content):
        publish_bytes(reader, content)
    publish(a.out / "run.json", data)
    print(reader)
    for order in study.ORDERS:
        print(order, stats["strict"][order])
    return 0 if stats["stable"] else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
