# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repeat the partial-list test with an explicit one-word instruction."""

import argparse
from pathlib import Path

import roster_report as report
import roster_study as study
from compute import Compute
from progress import publish
from rerank import fingerprint, read

HERE = study.HERE / "brief"
SUFFIX = " Answer with one word only. Do not explain."
SCHEMA = "apostate-roster-brief/1"


def questions(cases):
    return [[q + SUFFIX for q in row] for row in study.questions(cases)]


def identity(host):
    return {
        **study.identity(host),
        "format": SCHEMA,
        "questions": fingerprint(questions(study.examples())),
    }


def run(folder, cases, compute, limit, out, resume=False, host=None):
    return study.runner.run_grid(
        folder,
        cases,
        compute,
        limit,
        out,
        resume,
        schema=SCHEMA,
        rows=questions(cases),
        prepare=study.plan,
        registered=(identity(host), HERE) if host else None,
    )


def audit(host, data, pieces):
    return report.base.audit_grid(
        data,
        pieces,
        identity(host),
        HERE,
        study.ARMS,
        study.MIXED,
        study.check_inputs,
        blocks=study.BLOCKS,
    )


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / f"{h}.json"), pieces) for h in study.HOSTS}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=study.HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = Compute("cuda" if args.host == "gpu" else "cpu", "bfloat16", 24, 6)
    result = run(
        args.model, study.examples(), cfg, study.LIMIT, args.out, args.resume, args.host
    )
    publish(args.out / "run.json", result)
