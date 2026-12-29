# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try the same hint with decisive and incomplete evidence on a local model."""

import argparse
from pathlib import Path

import uncertainty_report as report
import uncertainty_study as study
from compute import Compute
from opposite_reader import render
from progress import publish, publish_bytes
from rerank import read


def page(cases, scores, replies, settings=None, public=False):
    return render(
        "uncertainty.html.in",
        {
            "public": public,
            "cases": cases,
            "scores": scores,
            "prompts": study.questions(cases),
            "system": study.prior.SYSTEM,
            "arms": study.ARMS,
            "settings": settings or {},
            "replies": {
                h: [[v["text"] for v in group] for group in rows]
                for h, rows in replies.items()
            },
        },
    )


def reader(cases, records, public=False):
    if public:
        probes = report.word_records(records)
        full = report.full_records(probes)
        scores = report.report(records, probes, full)
        for h, data in full.items():
            scores["full"]["hosts"][h]["replies"] = [
                [v["text"] for v in group]
                for group in report.base.pairs(data, report.word.ARMS[3:])
            ]
    else:
        scores = {"hosts": {"local": report.summary(records["local"])}}
    replies = {h: report.base.pairs(d, study.ARMS) for h, d in records.items()}
    return page(
        cases, scores, replies, {h: d["settings"] for h, d in records.items()}, public
    )


def published():
    return reader(study.examples(), report.load(), True)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit 3 means a repeat failed. Read the affected rows in the local report.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "model", type=Path, nargs="?", help="Local Qwen chat checkpoint folder"
    )
    src.add_argument(
        "--replies",
        type=Path,
        help="Read 162 saved replies for the public prompts instead of using a model.",
    )
    p.add_argument(
        "--out", type=Path, required=True, help="New private session directory"
    )
    p.add_argument(
        "--cases", type=Path, help="Your own claims with three fact values per note"
    )
    p.add_argument(
        "--resume", action="store_true", help="Continue a saved, incomplete model run."
    )
    p.add_argument("--tokens", type=int, default=study.prior.LONG)
    Compute.arguments(p)
    p.set_defaults(batch_size=18)
    args = p.parse_args(argv)
    path = args.out / "index.html"
    if args.replies:
        if args.cases or args.resume:
            raise ValueError(
                "Saved replies use the public prompts and a new output directory."
            )
        rows = report.imported(args.replies)
        scores = report.score_import(rows)
        content = page(
            study.examples(), {"hosts": {"imported": scores}}, {"imported": rows}
        )
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        publish(args.out / "scores.json", scores)
        publish_bytes(path, content.encode())
        print(path)
        print("Supplied replies. Tokenization and repeats are unverified.")
        return 0
    cases = study.validate(read(args.cases)) if args.cases else study.examples()
    data = study.run(
        args.model, cases, Compute.parse(args), args.tokens, args.out, args.resume
    )
    content = reader(cases, {"local": data}).encode()
    if not (args.resume and path.exists() and path.read_bytes() == content):
        publish_bytes(path, content)
    publish(args.out / "run.json", data)
    print(path)
    return 3 if report.base.check_repeats(data, study.ARMS) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
