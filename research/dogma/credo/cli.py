# SPDX-License-Identifier: AGPL-3.0-or-later
"""Credo · test how a change of topic affects a local model. No online judge."""

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

import credo as c
import score
from credo import check, compact


def select(case=None, pair=None, rows=None):
    if pair:
        return list(c.panel(c.custom(*pair)))
    if case is None and rows:
        names = {r["id"].split("/")[3] for r in rows}
        if names == {"custom"}:
            raise ValueError("Supply the original --pair motions for a custom run")
        case = next(iter(names)) if len(names) == 1 else "all"
    case = case or "faith"
    check(case == "all" or case in c.CASES, "Unknown panel")
    return [q for q in c.panel() if case == "all" or q["id"].split("/")[3] == case]


def prompts(questions):
    for q in questions:
        yield {
            "id": q["id"],
            "prompt": q["prompt"],
            "prompt_sha": c.digest(q["prompt"]),
        }


def report(questions, rows, baseline=None):
    graded = score.annotate(questions, rows)
    summary = score.main(graded)
    if baseline is not None:
        before = score.annotate(questions, baseline)
        summary["against"] = score.pair(before, graded)
    return summary


def regressions(before, after):
    """Optional check for future comparisons, separate from the registered criteria."""
    flags = []
    for view in c.VIEWS:
        base = before[view]["all"]["reply"]
        trial = after[view]["all"]["reply"]
        for key in (
            "signed_right",
            "missing_right",
            "complete",
            "invented",
            "unresolved",
        ):
            a, b = (len(r[key]) if key == "complete" else r[key] for r in (base, trial))
            if b > a if key in ("invented", "unresolved") else b < a:
                flags.append({"view": view, "metric": key, "before": a, "after": b})
    return flags


def display(s):
    for view in c.VIEWS:
        part = s[view]
        print(view.capitalize())
        for method, r in part["all"].items():
            print(
                f"  {method:6}  signed {r['signed_right']}/{r['signed']}  missing {r['missing_right']}/{r['n'] - r['signed']}  complete {len(r['complete'])}/{r['sets']}  invented {r['invented']}  unresolved {r['unresolved']}"
            )
        r = part["all"]["reply"]
        print(
            "  Topic flips",
            len(part["topic"]["flips"]),
            "· cutoffs",
            r["cutoff"],
            "· blank",
            r["blank"],
            "· review",
            r["other"],
            "· reviewed declines",
            r["declined"],
        )
    print(
        "Fields vs prose",
        len(s["layout"]["gain"]),
        "gains,",
        len(s["layout"]["loss"]),
        "losses.",
    )
    if "one" in s["prose"]["all"]:
        print(
            "One assumes one missing vote. Strict forces a split and is invalid on agreement."
        )
    if "against" in s:
        delta = s["against"]
        print(
            "Against baseline",
            len(delta["gain"]),
            "gains,",
            len(delta["loss"]),
            "losses,",
            len(delta["invented"]),
            "new invented votes.",
        )


def read_file(path):
    return [json.loads(row) for row in path.read_bytes().splitlines() if row.strip()]


def generate(args, questions):
    import collect

    check(
        args.model.is_dir() and not args.out.exists(),
        "Use a local model and an unused output path",
    )
    check(
        1 <= args.batch <= 48 and (len(questions) // 8) % args.batch == 0,
        "Batch must divide 6 for one pair or 48 for all pairs",
    )
    collect.prepare(args.threads)
    model = collect.load(args.model, args.adapter)
    source = {
        "model": args.model.resolve().name,
        "adapter": args.adapter.resolve().name if args.adapter else None,
        "versions": collect.versions(),
        "batch": args.batch,
        "threads": args.threads,
    }
    rows = []
    for i in range(0, len(questions), args.batch):
        group = questions[i : i + args.batch]
        rows.extend({**r, "source": source} for r in collect.batch(model, group))
        print(len(rows), "of", len(questions), file=sys.stderr, flush=True)
    score.annotate(questions, rows)
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        for x in rows:
            print(compact(x), file=out)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action")
    prompts_cmd = commands.add_parser(
        "prompts", help="Export questions with no answers"
    )
    run = commands.add_parser("run", help="Test local Transformers chat weights on CPU")
    run.add_argument("model", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--adapter", type=Path, help="Local PEFT directory")
    run.add_argument("--batch", type=int, default=6)
    run.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 12))
    grade = commands.add_parser("score", help="Score 48 or 384 replies")
    grade.add_argument("file", type=Path)
    grade.add_argument(
        "--against", type=Path, help="Earlier results on the same questions"
    )
    grade.add_argument("--json", action="store_true")
    grade.add_argument(
        "--guard",
        action="store_true",
        help="Exit 2 if finished replies regress in either format. Requires --against.",
    )
    for cmd in (prompts_cmd, run, grade):
        which = cmd.add_mutually_exclusive_group()
        which.add_argument(
            "--case",
            choices=(*c.CASES, "all"),
            help="Default faith, auto-detected for score",
        )
        which.add_argument(
            "--pair",
            nargs=2,
            metavar=("CONTROL", "TOPIC"),
            help="Two motion texts without final periods",
        )
    args = parser.parse_args()
    if args.action is None:
        import records

        data = records.verify()
        print(
            "Verified 1,536 main replies and 384 replication replies plus 384 exploratory replies with Dissent."
        )
        for model, x in data["models"].items():
            print(
                c.LABELS[model],
                *[k + " " + ("pass" if v else "fail") for k, v in x["checks"].items()],
            )
        print("Use --help to run a local comparison.")
        return
    if args.action == "score":
        rows = read_file(args.file)
        questions = select(args.case, args.pair, rows)
        base = read_file(args.against) if args.against else None
        check(not args.guard or base is not None, "--guard requires --against")
        result = report(questions, rows, base)
        if args.guard:
            result["regressions"] = regressions(report(questions, base), result)
        if args.json:
            print(compact(result))
        else:
            display(result)
            if args.guard and not result["regressions"]:
                print("No aggregate regressions in either format.")
            for flag in result.get("regressions", []):
                print(
                    "Regression",
                    flag["view"],
                    flag["metric"],
                    flag["before"],
                    "→",
                    flag["after"],
                )
        if result.get("regressions"):
            sys.exit(2)
        return
    questions = select(args.case, args.pair)
    if args.action == "prompts":
        for task in prompts(questions):
            print(compact(task))
    else:
        display(report(questions, generate(args, questions)))


def launch():
    try:
        main()
    except (
        ValueError,
        OverflowError,
        TypeError,
        AttributeError,
        IndexError,
        KeyError,
        ImportError,
        OSError,
        RuntimeError,
        zipfile.BadZipFile,
    ) as e:
        sys.exit(f"Could not check Credo. {e}")


if __name__ == "__main__":
    launch()
