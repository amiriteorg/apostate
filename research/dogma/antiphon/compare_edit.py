# SPDX-License-Identifier: AGPL-3.0-or-later
"""Antiphon · compare two Litany runs and collect the answers an edit lost."""

import argparse
import http.client
import sys
import zipfile
from pathlib import Path

import antiphon as a
from antiphon import check, l, measure

# isort: split
import bench


def minimal(pairs, name):
    return [
        {
            "id": x["id"],
            "prompt_sha": x["prompt_sha"],
            "text": x[name]["text"],
            "finish": x[name]["finish"],
        }
        for x in pairs
    ]


def evidence_payload(pairs, report):
    """Reuse the question text and show the original replies, never inserted as HTML."""
    rows = []
    for p in pairs:
        votes = []
        for name in a.MODELS:
            answer = p[name]
            votes.append(
                [
                    answer["text"],
                    answer["status"],
                    answer["correct"],
                    answer["reply"],
                    answer.get("logits"),
                ]
            )
        rows.append(
            [p["form"], p["case_id"], p["prompt"], p["expected"], p["effect"], *votes]
        )
    return {"rows": rows, "grid": list(l.CELLS), "report": report}


def reader(pairs, report, *, published=False):
    data = evidence_payload(pairs, report)
    data["published"] = published
    css = (
        (a.HERE.parent / "style.css").read_bytes()
        if not zipfile.is_zipfile(sys.argv[0]) and not (a.HERE / "style.css").is_file()
        else a.read("style.css")
    )
    src = a.read("index.html.in").decode()
    return (
        src.replace("@@STYLE@@", css.decode())
        .replace("@@DATA@@", l.c.compact(data).replace("<", r"\u003c"))
        .encode()
    )


def save(folder, pairs, report):
    files = {"index.html": reader(pairs, report), **a.retest(pairs)}
    folder.mkdir()
    for name, value in files.items():
        with (folder / name).open("xb") as f:
            f.write(value)


def regression_set(folder):
    qs = bench.load(folder / "key.jsonl")
    tasks = bench.load(folder / "prompts.jsonl")
    check(qs, "No lost answers to recheck")
    check(
        tasks == measure.tasks(qs) and len({x["id"] for x in qs}) == len(qs),
        "Changed regression prompts",
    )
    return qs


def recheck(qs, rows):
    grades = measure.grade(qs, rows)
    missed = [k for k, x in grades.items() if not x["correct"]]
    print(
        f"Recovered {len(grades) - len(missed)} of {len(grades)} previously lost answers."
    )
    for key in missed:
        print("Still wrong", key)
    return 2 if missed else 0


def describe(report):
    for k, label in (
        ("all", "All prompts"),
        ("grid", "Twelve layouts"),
        ("controls", "Controls"),
    ):
        v = report[k]
        if v["n"]:
            print(
                label,
                f"{v['base']['right']} → {v['edit']['right']} of {v['n']} correct · {v['gain']} gains · {v['loss']} losses",
            )
    print(
        "Correct in all twelve",
        len(report["always"]["base"]),
        "→",
        len(report["always"]["edit"]),
    )
    if report["losses"]:
        print("First loss", report["losses"][0])
    if report["lost_always"]:
        print("Lost across-layout reliability", *report["lost_always"])


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("run", "prompts"):
        bench.main()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    for action, helptext in (
        ("run", "Run a full Litany test with local weights or a loopback server"),
        ("prompts", "Print Litany prompts without answers"),
    ):
        sub.add_parser(action, help=helptext)
    cmp = sub.add_parser(
        "compare", help="Regrade both runs and isolate gains and losses"
    )
    cmp.add_argument("base", type=Path)
    cmp.add_argument("trial", type=Path)
    cmp.add_argument(
        "--cases", type=Path, help="Use the same custom Litany cases for both runs"
    )
    cmp.add_argument(
        "--save",
        type=Path,
        metavar="DIR",
        help="Make a private report, lost prompts and a separate key in a new directory",
    )
    cmp.add_argument("--json", action="store_true")
    cmp.add_argument(
        "--guard", action="store_true", help="Exit 2 on any newly incorrect prompt"
    )
    replay = sub.add_parser("retry", help="Rerun just the lost prompts, one at a time")
    replay.add_argument("folder", type=Path)
    replay.add_argument("model")
    replay.add_argument("out", type=Path)
    replay.add_argument("--server")
    replay.add_argument("--adapter", type=Path)
    replay.add_argument("--resume", action="store_true")
    replay.add_argument("--threads", type=int, default=12)
    verify = sub.add_parser("check", help="Grade a new file against saved losses")
    verify.add_argument("folder", type=Path)
    verify.add_argument("replies", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        base = bench.load(args.base)
        qs = bench.select(cases=args.cases, rows=base)
        pairs, summary = a.compare(qs, base, bench.load(args.trial))
        if args.save:
            save(args.save, pairs, summary)
        if args.json:
            print(l.c.compact(summary))
        else:
            describe(summary)
        return 2 if args.guard and summary["losses"] else 0
    if args.action in ("retry", "check"):
        qs = regression_set(args.folder)
        if args.action == "retry":
            args.cases = args.folder / "key.jsonl"
            args.batch = None if args.server else 1
            rows = bench.generate(args, qs)
        else:
            rows = bench.load(args.replies)
        return recheck(qs, rows)
    import check_edit

    check_edit.receipt()
    summary = check_edit.verify()
    print("Verified 720 paired prompts and 96 disabled-adapter checks.")
    describe(summary)
    print("Use --help to check your own model or edit.")
    return 0


def launch():
    try:
        sys.exit(main())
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
        sys.exit(f"Could not run Antiphon. {exc}")


if __name__ == "__main__":
    launch()
