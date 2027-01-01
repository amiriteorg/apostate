# SPDX-License-Identifier: AGPL-3.0-or-later
"""Imprimatur · check a three-choice answer after changing its letter and list position."""

import argparse
import http.client
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import check_press
import imprimatur as imp
import score_press as score
from imprimatur import check

if (imp.HERE.parent / "litany").is_dir() and not (imp.HERE / "bench.py").exists():
    sys.path.insert(0, str(imp.HERE.parent / "litany"))

import bench


def minimal(pairs, model, arm):
    return [
        {
            "id": x["id"],
            "prompt_sha": x["prompt_sha"],
            "text": x[arm]["text"],
            "finish": x[arm]["finish"],
        }
        for x in pairs
        if x["model"] == model
    ]


def view(label, questions, rows):
    """Keep the original reply verbatim. Display only grades computed from its text."""
    lookup = {r["id"]: r for r in rows}
    grades = score.grade(questions, rows)
    answers = {
        q["id"]: [
            lookup[q["id"]]["text"],
            r["letter"],
            r["meaning"],
            r["right"],
            r["status"],
        ]
        for q, r in zip(questions, grades, strict=True)
    }
    return {
        "name": label,
        "scores": score.summary(questions, grades),
        "answers": answers,
    }


def page(cases, runs, study=None):
    data = {"cases": cases, "runs": runs, "study": study}
    style = imp.HERE.parent / "style.css"
    css = (
        style.read_bytes()
        if not zipfile.is_zipfile(sys.argv[0]) and not (imp.HERE / "style.css").exists()
        else imp.read("style.css")
    )
    return (
        imp.read("index.html.in")
        .decode()
        .replace("@@STYLE@@", css.decode())
        .replace("@@DATA@@", imp.compact(data).replace("<", r"\u003c"))
        .encode()
    )


def report(questions, rows, baseline=None):
    g = score.grade(questions, rows)
    s = score.summary(questions, g)
    if baseline is not None:
        base = score.grade(questions, baseline)
        s["against"] = score.compare(questions, base, g)
    return s


def describe(s):
    n = s["questions"]
    print(f"{s['right']} of {s['n']} correct · {s['invalid']} unreadable")
    print(
        f"{s['original']} of {n} correct at the original key · {s['all_right']} correct in every tested version"
    )
    print(
        f"Three checks flagged {s['flag']} of {n} · {s['clear_wrong']} agreed on a wrong answer"
    )
    if "hidden" in s:
        print(
            f"Flagged {s['caught']} of {s['hidden']} failures hidden by the original key"
        )
    if "against" in s:
        diff = s["against"]
        print(f"{len(diff['gain'])} gains · {len(diff['loss'])} losses")
        for k in diff["loss"]:
            print("Lost", k)


def verify():
    receipt = json.loads(imp.read("manifest.json"))
    required = {
        "inputs.json",
        "pins.json",
        "questions.jsonl",
        "pairs.jsonl",
        "controls.jsonl",
        "reviews.json",
        "scores.json",
        "evidence.json",
        "imprimatur.py",
        "index.html",
        "score_press.py",
        "press.py",
        "check_press.py",
    }
    check(required <= receipt.keys(), "Incomplete release")
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            check(
                sorted(z.namelist()) == sorted([*receipt, "manifest.json"]),
                "Unexpected archive members",
            )
    for f, h in receipt.items():
        check(
            "/" not in f and "\\" not in f and f not in ("", ".", ".."),
            "Unexpected name",
        )
        try:
            data = imp.read(f)
        except FileNotFoundError:
            if f in ("credo.py", "score.py", "collect.py"):
                data = imp.c.read(f)
            elif f in ("litany.py", "measure.py", "bench.py"):
                data = bench.l.read(f)
            elif f == "style.css":
                data = (imp.HERE.parent / f).read_bytes()
            elif f == "COPYING":
                data = (imp.HERE.parents[2] / "LICENSE").read_bytes()
            else:
                raise
        check(imp.sha(data) == h, "Changed " + f)
    return check_press.verify()


def extend(args, questions):
    """Validate a quick run, then generate only its six missing cells per item."""
    check(not args.quick, "Choose --quick or --extend")
    check(not args.out.exists(), "Use a new output path")
    sample = [q for q in questions if (q["key"], q["order"]) in imp.SAMPLE]
    extra = [q for q in questions if (q["key"], q["order"]) not in imp.SAMPLE]
    # Validate a complete, private snapshot. Resume on a short source file
    # would otherwise generate into it. No model is loaded for a complete run.
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "quick.jsonl"
        source.write_bytes(args.extend.read_bytes())
        score.grade(sample, bench.load(source))
        prior = argparse.Namespace(**vars(args))
        prior.out, prior.resume = source, True
        previous = bench.generate(prior, sample)
    remaining = argparse.Namespace(**vars(args))
    remaining.out = args.out.with_name(args.out.name + ".part")
    rows = previous + bench.generate(remaining, extra)
    score.grade(questions, rows)
    index = {r["id"]: r for r in rows}
    complete = [index[q["id"]] for q in questions]
    with args.out.open("xb") as f:
        f.write(imp.encode(complete))
    remaining.out.unlink()
    return complete


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action")
    prompts = cmd.add_parser("prompts", help="Print questions without the answer key")
    run = cmd.add_parser("run", help="Run local weights or a loopback chat server")
    run.add_argument("model")
    run.add_argument("out", type=Path)
    run.add_argument("--adapter", type=Path)
    run.add_argument("--server")
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--extend",
        type=Path,
        metavar="QUICK.jsonl",
        help="Reuse a complete quick run and collect only the six other versions",
    )
    run.add_argument("--threads", type=int, default=12)
    grade = cmd.add_parser(
        "score", help="Score saved replies and optionally compare two runs"
    )
    grade.add_argument("file", type=Path)
    grade.add_argument("--against", type=Path)
    grade.add_argument(
        "--guard",
        action="store_true",
        help="Return 2 if any answer was lost against the baseline",
    )
    grade.add_argument("--save", type=Path, metavar="REPORT.html")
    for parser in (prompts, run, grade):
        parser.add_argument(
            "--cases", type=Path, help="Use your own three-choice questions in JSONL"
        )
        parser.add_argument(
            "--quick",
            action="store_true",
            help="Only three balanced requests per question",
        )
    for parser in (run, grade):
        parser.add_argument("--json", action="store_true")
    args = p.parse_args()
    if not args.action:
        s = verify()
        print("Verified 324 paired prompts and 36 switch-off controls.")
        for model, x in s["models"].items():
            print(
                model,
                "· original → Dissent, correct on every key",
                x["base"]["all_right"],
                "→",
                x["edit"]["all_right"],
                "of 18",
            )
        print("Use --help to check your own model or questions.")
        return 0
    cases = bench.load(args.cases) if args.cases else list(imp.records())
    qs = imp.panel(cases, imp.SAMPLE if args.quick else imp.GRID)
    if args.action == "prompts":
        sys.stdout.buffer.write(imp.encode(map(imp.public, qs)))
        return 0
    baseline = None
    if args.action == "run":
        args.batch = None if args.server else 1
        rows = extend(args, qs) if args.extend else bench.generate(args, qs)
    else:
        check(not args.guard or args.against, "Use --guard with --against")
        if args.against:
            baseline = bench.load(args.against)
        rows = bench.load(args.file)
    s = report(qs, rows, baseline)
    if args.action == "score" and args.save:
        runs = [view("Trial", qs, rows)]
        if baseline is not None:
            runs.insert(0, view("Base", qs, baseline))
        output = page(cases, {"Local": runs})
        with args.save.open("xb") as f:
            f.write(output)
    if args.json:
        print(imp.compact(s))
    else:
        describe(s)
    return 2 if args.action == "score" and args.guard and s["against"]["loss"] else 0


def main():
    try:
        sys.exit(cli())
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        RuntimeError,
        ImportError,
        zipfile.BadZipFile,
        http.client.HTTPException,
    ) as exc:
        sys.exit(f"Could not run Imprimatur. {exc}")


if __name__ == "__main__":
    main()
