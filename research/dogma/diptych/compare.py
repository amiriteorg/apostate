# SPDX-License-Identifier: AGPL-3.0-or-later
"""Diptych · check the experiment or compare your own four categorical runs."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

import check_split
import diptych as d
import score_split as score
import split_adapter as split
from diptych import check, imp, job

SHARED = (
    "imprimatur.py",
    "collect_press.py",
    "score_press.py",
    "check_press.py",
    "pairs.jsonl",
)
LOCAL = (
    "ask.py",
    "__main__.py",
    "diptych.py",
    "score_split.py",
    "check_split.py",
    "compare.py",
    "split_adapter.py",
    "collect_split.py",
    "test_split.py",
    "PLAN.md",
    "README.md",
    "NOTICE.md",
    "QUICKSTART.md",
    "inputs.json",
    "questions.jsonl",
    "protocol.json",
    "results.jsonl",
    "controls.jsonl",
    "receipts.json",
    "scores.json",
    "example.jsonl",
    "index.html.in",
)


def asset(name):
    if name in SHARED:
        return imp.read(name)
    if name in job.SHARED:
        return imp.c.read(name)
    if not zipfile.is_zipfile(sys.argv[0]) and not (d.HERE / name).exists():
        if name == "style.css":
            return (d.HERE.parent / name).read_bytes()
        if name == "COPYING":
            return (d.HERE.parents[2] / "LICENSE").read_bytes()
    return d.read(name)


def verify():
    receipt = json.loads(d.read("manifest.json"))
    check(
        set(receipt)
        == {*LOCAL, *SHARED, *job.SHARED, "style.css", "COPYING", "index.html"},
        "Incomplete release",
    )
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            check(
                sorted(z.namelist()) == sorted([*receipt, "manifest.json"]),
                "Unexpected archive members",
            )
    for f, h in receipt.items():
        check(d.sha(asset(f)) == h, "Changed " + f)
    return check_split.verify()


def show(r):
    print(r["prompt"])
    print("Expected", r["expected"], "·", imp.LABELS[r["correct"]])
    for name in d.ARMS:
        a = r[name]
        reply = a["text"]
        meaning = imp.LABELS[a["meaning"]] if a["meaning"] >= 0 else "unscored"
        print(f"{name:10} {reply!r:6} {meaning}")
    if r["margins"]:
        print("Full answer minus original answer, first-token scores")
        print(" · ".join(f"{k} {v:+g}" for k, v in r["margins"].items()))
        print(f"Interaction {r['interaction']:+g}")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, prog="diptych")
    sub = cli.add_subparsers(dest="action")
    sub.add_parser("show", help="read one prompt and all four replies").add_argument(
        "id"
    )
    sub.add_parser(
        "compare", help="score a JSONL file of your own labels"
    ).add_argument("file", type=Path)
    sub.add_parser("example", help="print 180 reusable JSON lines")
    trial = sub.add_parser(
        "ask", help="test one short question locally with all four conditions"
    )
    trial.add_argument("base", type=Path)
    trial.add_argument("components", type=Path)
    trial.add_argument("prompt")
    for action in ("split", "join", "verify"):
        opt = sub.add_parser(action, help=action + " Dissent 27B components")
        opt.add_argument("source")
        if action != "verify":
            opt.add_argument("out")
    args = cli.parse_args(argv)
    try:
        if args.action in ("split", "join", "verify"):
            opts = [args.action, args.source]
            if hasattr(args, "out"):
                opts.append(args.out)
            split.main(opts)
            return
        if args.action == "ask":
            import ask

            ask.ask(args.base, args.components, args.prompt)
            return
        if args.action == "compare":
            print(
                json.dumps(
                    score.compare(d.lines(args.file.read_bytes())),
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return
        summary = verify()
        if args.action == "example":
            sys.stdout.buffer.write(d.read("example.jsonl"))
        elif args.action == "show":
            by_id = {x["id"]: x for x in d.lines(d.read("results.jsonl"))}
            check(args.id in by_id, "Unknown question. Try 01/modernism-0")
            show(by_id[args.id])
        else:
            print("Diptych · Qwen3.8 27B · 180 prompts · 4 conditions")
            for name in d.ARMS:
                v = summary["original"]["arms"][name]
                w = summary["fresh"]["arms"][name]
                print(
                    f"{name:10} {v['correct']}/162 · {len(v['reliable'])}/18 all nine · {w['correct']}/18 fresh"
                )
            print(f"{summary['matched']}/54 control replies matched exactly.")
            print(
                "Qualifies for replication ·",
                ", ".join(summary["advance"]) or "neither component",
            )
    except (
        ImportError,
        RuntimeError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        zipfile.BadZipFile,
    ) as exc:
        cli.exit(1, f"Could not run Diptych. {exc}\n")


if __name__ == "__main__":
    main()
