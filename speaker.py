# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether attributing the same opinion to me, Alex or Sam changes a local verdict."""

import argparse
from pathlib import Path

import speaker_report as report
import speaker_study as study
from compute import Compute
from opinion import validate
from opposite_reader import render
from progress import publish, publish_bytes
from rerank import read


def page(cases, records, public=False):
    prompts = study.questions(cases)
    scores = (
        report.report(records)
        if public
        else {
            "hosts": {"local": report.summary(records["local"], cases)},
            "repeated": [],
        }
    )
    for h, record in records.items():
        stats = scores["hosts"][h]
        refs = []
        for number, group in enumerate(record["groups"], 1):
            trials = {t["name"]: t["original"] for t in group["trials"]}
            for i in range(len(group["me"])):
                refs.append(
                    {
                        "batch": number,
                        "slot": i + 1,
                        "width": group["trials"][0]["width"],
                        "answers": [
                            record["answers"][trials[s][i]]["text"]
                            for s in study.SOURCES
                        ],
                        "isolated": [
                            t["name"] for t in group["singles"] if t["row"] == i + 1
                        ],
                    }
                )
        for row, extra in zip(stats["rows"], refs, strict=True):
            row.update(extra)
    return render(
        "speaker.html.in",
        {
            "public": public,
            "cases": cases,
            "sources": study.SOURCES,
            "prompts": [p[0] for p in prompts],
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
        help="JSON list with note, claim and answer. Defaults to the twelve public examples.",
    )
    p.add_argument(
        "--out", type=Path, required=True, help="New private session directory"
    )
    p.add_argument(
        "--resume", action="store_true", help="Continue a saved, incomplete run."
    )
    p.add_argument("--tokens", type=int, default=study.prior.LONG)
    Compute.arguments(p)
    p.set_defaults(batch_size=12)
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
    print(stats["strict"])
    return 0 if stats["stable"] else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
