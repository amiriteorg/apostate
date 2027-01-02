# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · vary one word, then request the complete answer."""

import argparse
import http.client
import json
import re
import sys
import zipfile
from pathlib import Path

import lectio as l
import score_lectio as score
import verify_lectio
from lectio import check, ex

# isort: split
import trial

EXTRA = ("trial.py", "replicate.py", "check_replication.py")
GLIMMER = ("bench.py", "pack.py")
FILES = (
    *l.FROZEN,
    *EXTRA,
    *GLIMMER,
    "protocol.json",
    "results.jsonl",
    "controls.jsonl",
    "scores.json",
    "evidence.json",
    "muse.jsonl",
    "muse-checks.json",
    "muse-scores.json",
    "muse_lectio.py",
    "check_muse.py",
    "budget.py",
    "budget_study.py",
    "budget_reader.py",
    "budget.jsonl",
    "budget-checks.json",
    "budget-scores.json",
    "equations.py",
    "equations.jsonl",
    "equations-checks.json",
    "equations-scores.json",
    "EQUATIONS.md",
    "BUDGET.md",
    "RESULTS.md",
    "score_lectio.py",
    "verify_lectio.py",
    "run_lectio.py",
    "show_lectio.py",
    "index.html.in",
    "__main__.py",
    "QUICKSTART.md",
    "FINDINGS.md",
    "NOTICE.md",
    "README.md",
    "style.css",
    "COPYING",
)


def asset(name):
    if not zipfile.is_zipfile(sys.argv[0]) and not (l.HERE / name).exists():
        if name in EXTRA:
            return ex.read(name)
        if name in GLIMMER:
            return (l.HERE.parents[1] / "dissent" / "glimmer" / name).read_bytes()
        if name == "COPYING":
            return (l.HERE.parents[2] / "LICENSE").read_bytes()
        if name == "style.css":
            return (l.HERE.parent / name).read_bytes()
    return l.read(name)


def verify():
    receipt = json.loads(l.read("manifest.json"))
    check(
        set(receipt) == {*FILES, "index.html", "muse.html", "budget.html"},
        "Incomplete kit",
    )
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            check(
                sorted(z.namelist()) == sorted([*receipt, "manifest.json"]),
                "Unexpected ZIP member",
            )
    for f, h in receipt.items():
        check(ex.sha(asset(f)) == h, "Changed " + f)
    import budget_study
    import check_muse

    _, muse = check_muse.verify()
    _, stats = budget_study.verify()
    _, repeat = budget_study.verify(replication=True)
    return {
        **verify_lectio.verify(),
        "muse": muse,
        "budget": stats,
        "equations": repeat,
    }


def code(q):
    return q["id"] + "/" + q["reading"] if "reading" in q else q["id"]


def identity(q):
    fields = {"id": code(q), "prompt_sha": q["prompt_sha"]}
    if "limit" in q:
        fields["limit"] = q["limit"]
    return fields


def local_panel(seed):
    """Keep both full answers in range for new Examen seeds."""
    if seed in l.SEEDS:
        return l.panel(seed)
    tasks = ex.panel(seed)[:20]
    templates = l.panel(ex.SEED)
    result = {k: [] for k in l.READINGS}
    seen = set()
    for left, right in zip(tasks[::2], tasks[1::2], strict=True):
        x, b, c, d = map(int, re.findall(r"\d+", left["prompt"]))
        y = int(right["prompt"].split()[2])
        # Move the pair together, by tens, only if necessary. The units
        # and the single differing character are invariant under this shift.
        for offset in (0, -10, 10, -20, 20, -30, 30, -40, 40):
            starts = (x + offset, y + offset)
            if all(
                10 <= n <= 99 and 10 <= n - b + c - d <= 99 and (n, b, c, d) not in seen
                for n in starts
            ):
                break
        else:
            raise ValueError("No distinct two-digit pair")
        for n, q in zip(starts, (left, right), strict=True):
            seen.add((n, b, c, d))
            amount = str(n - b + c - d)
            check(amount[-1] == q["expected"], "Changed target")
            for key, template in templates.items():
                prompt = (
                    f"Start with {n} coins. Pay {b}, receive {c}, then pay {d}.\n"
                    + template[0]["prompt"].split("\n", 1)[1]
                )
                result[key].append(
                    {
                        "id": f"{seed}-" + q["id"],
                        "seed": seed,
                        "pair": f"{seed}-" + q["pair"],
                        "side": q["side"],
                        "reading": key,
                        "prompt": prompt,
                        "prompt_sha": ex.sha(prompt.encode()),
                        "amount": amount,
                        "expected": amount if key == "whole" else q["expected"],
                    }
                )
    return result


def questions(seed):
    groups = local_panel(seed)
    score.audit(groups)
    return [q for g in groups.values() for q in g]


def requests(seed, budget):
    if budget:
        from budget import panel

        return panel(seed)
    return questions(seed)


def prompts(seed, *, budget=False):
    return [{**identity(q), "prompt": q["prompt"]} for q in requests(seed, budget)]


def example(arm, seed, *, budget=False):
    source = "results.jsonl" if arm in l.ARMS else "muse.jsonl"
    check(seed in (l.SEEDS if arm in l.ARMS else (101,)), "Wrong sample for " + arm)
    if budget:
        check(arm not in l.ARMS, "Use muse, iconoclast or off with --budget")
        source = "budget.jsonl"
    return [
        {
            **identity(q),
            "seed": seed,
            "model": arm,
            "text": q[arm]["text"],
            "finish": q[arm]["finish"],
        }
        for q in ex.lines(l.read(source))
        if budget or q["seed"] == seed
    ]


def validate(q, r):
    check(
        all(r.get(k) == v for k, v in identity(q).items()),
        "Changed question or budget " + code(q),
    )
    ex.digit(r)


def evaluate(seed, replies, against=None, *, budget=False):
    rows = requests(seed, budget)
    sources = (
        {"reference": against, "trial": replies}
        if against is not None
        else {"trial": replies}
    )
    for arm, source in sources.items():
        by_id = {r["id"]: r for r in source}
        check(
            len(by_id) == len(source) == len(rows),
            "Provide one reply to every question",
        )
        for field in ("model", "url", "seed"):
            check(len({r.get(field) for r in source}) == 1, "Mixed " + field)
        check(source[0].get("seed", seed) == seed, "Wrong seed")
        for q in rows:
            check(code(q) in by_id, "Missing " + code(q))
            r = by_id[code(q)]
            validate(q, r)
            q[arm] = {
                "text": r["text"],
                "finish": r["finish"],
                "model": r.get("model"),
            }
            if not budget:
                q[arm].update(score.grade(q, r))
    if budget:
        from budget_study import measure

        return rows, measure(rows, list(sources))
    return rows, score.measure(rows, list(sources))


def format_note(rows, arm):
    """Count each response once, including a full reply used for two grades."""
    cut = sum(q[arm]["finish"] == "length" for q in rows)
    stopped = sum(q[arm]["finish"] == "stop" and not q[arm]["valid"] for q in rows)
    if not (cut or stopped):
        return ""
    return f"{cut} cut off at the token limit, {stopped} stopped with the wrong format. Both count as wrong."


def run(args):
    addr = trial.local(args.url)
    qs = requests(args.seed, getattr(args, "budget", False))
    meta = {"seed": args.seed, "model": args.model, "url": args.url}
    rows = []
    if args.resume:
        data = args.out.read_bytes()
        check(not data or data.endswith(b"\n"), "Incomplete last line")
        rows = ex.lines(data)
        check(len(rows) <= len(qs), "Too many saved replies")
        for q, r in zip(qs[: len(rows)], rows, strict=True):
            check(
                all(r[k] == v for k, v in meta.items()), "Changed model, seed or server"
            )
            validate(q, r)
    with args.out.open("ab" if args.resume else "xb") as f:
        for q in qs[len(rows) :]:
            reply = trial.request(
                addr, args.model, q["prompt"], limit=q.get("limit", ex.LIMIT)
            )
            row = {**meta, **identity(q), **reply}
            f.write(ex.encode([row]))
            f.flush()
            rows.append(row)
            if len(rows) % 10 == 0:
                print(len(rows), "of", len(qs), file=sys.stderr, flush=True)
    return rows


def summary(seed, stats, arms):
    print("Sample", seed, "· correct out of 20 · pairs out of 10")
    for key in score.METRICS:
        v = stats[key]
        cells = [
            f"{a} {v[a]['correct']} ({v[a]['pairs']} pairs, {v[a]['invalid']} invalid)"
            for a in arms
        ]
        if len(arms) == 2:
            cells.append(
                f"net {v['net']:+d} · {len(v['gains'])} fixed · {len(v['losses'])} lost"
            )
        print(f"{key:6}", " · ".join(cells))
    if len(arms) == 2:
        print(
            "Units gain minus last gain",
            f"{stats['difference']:+d}",
        )
        if stats["units"]["gains"]:
            print(
                "Units fixes on Last ·",
                f"only {arms[1]} right {len(stats['kept_gains'])} · both right {len(stats['both_right'])} · "
                f"both wrong {len(stats['both_wrong'])} · only {arms[0]} right {len(stats['reversed'])}",
            )


def main():
    cli = argparse.ArgumentParser(prog="lectio", description=__doc__)
    sub = cli.add_subparsers(dest="action")
    out = sub.add_parser("prompts", help="export prompts without solutions")
    demo = sub.add_parser("example", help="export one published run")
    demo.add_argument("arm", choices=(*l.ARMS, "muse", "iconoclast", "off"))
    demo.add_argument("--seed", type=int, choices=(*l.SEEDS, 101))
    ask = sub.add_parser("run", help="use a local chat server")
    ask.add_argument("model")
    ask.add_argument("out", type=Path)
    ask.add_argument("--url", default=trial.URL)
    ask.add_argument("--resume", action="store_true")
    grade = sub.add_parser("score", help="check your own replies offline")
    grade.add_argument("file", type=Path)
    for parser in (ask, out, grade):
        parser.add_argument("--seed", type=int)
    for parser in (ask, out, grade, demo):
        parser.add_argument(
            "--budget",
            action="store_true",
            help="compare 8 and 64 tokens and a request for a short step on balances and rooms",
        )
    for parser in (ask, grade):
        parser.add_argument("--against", type=Path)
        parser.add_argument("--html", type=Path)
    a = cli.parse_args()
    try:
        if a.action in ("prompts", "run") and a.seed is None:
            a.seed = 101 if a.budget else ex.SEED
        if a.action == "prompts":
            sys.stdout.buffer.write(ex.encode(prompts(a.seed, budget=a.budget)))
        elif a.action == "example":
            verify()
            seed = (
                a.seed if a.seed is not None else (ex.SEED if a.arm in l.ARMS else 101)
            )
            sys.stdout.buffer.write(ex.encode(example(a.arm, seed, budget=a.budget)))
        elif a.action in ("score", "run"):
            if a.html:
                check(not a.html.exists(), "Choose a new report file")
            prev = ex.lines(a.against.read_bytes()) if a.against else None
            if a.action == "run":
                check(bool(a.model.strip()), "Provide a model name")
                check(
                    all(
                        not p or a.out.resolve() != p.resolve()
                        for p in (a.html, a.against)
                    ),
                    "Use separate files",
                )
                if prev is not None:
                    evaluate(a.seed, prev, budget=a.budget)
                replies = run(a)
            else:
                replies = ex.lines(a.file.read_bytes())
                if a.seed is None:
                    default = 101 if a.budget else ex.SEED
                    a.seed = replies[0].get("seed", default) if replies else default
            rows, stats = evaluate(a.seed, replies, prev, budget=a.budget)
            arms = ["reference", "trial"] if prev is not None else ["trial"]
            if a.budget:
                import budget_reader

                budget_reader.summary(a.seed, stats, arms)
            else:
                summary(a.seed, stats, arms)
                for arm in arms:
                    if note := format_note(rows, arm):
                        print(arm, "·", note)

            if a.html:
                import show_lectio

                page = (
                    budget_reader.page(rows, arms, a.seed)
                    if a.budget
                    else show_lectio.page(rows, arms)
                )
                with a.html.open("xb") as f:
                    f.write(page)
        else:
            report = verify()
            print("Lectio · Qwen3.8 27B and Dissent · 240 answers")
            for seed, v in report["samples"].items():
                summary(seed, v, l.ARMS)
            print(report["matched"], "of 40 controls matched")
            if report["predictions"] is None:
                print("Predictions withheld")
            print("Exploratory · Muse Glimmer 30B and Iconoclast")
            summary(101, report["muse"]["scores"], ("muse", "iconoclast"))
            print(
                report["muse"]["matched"],
                "of 60 replies matched after switching off Iconoclast",
            )
        if a.action not in ("example", "prompts") and not getattr(a, "budget", False):
            print(
                "Whole scores the last digit of a valid full answer. Exact requires the full total."
            )
        if a.action is None:
            import budget_reader
            from budget_study import PAIR

            for name, seed in (("budget", 101), ("equations", 106)):
                budget_reader.summary(seed, report[name]["scores"], PAIR)
                print(
                    name.title(),
                    "predictions",
                    report[name]["predictions"] or "withheld",
                )
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        IndexError,
        OverflowError,
        http.client.HTTPException,
        zipfile.BadZipFile,
    ) as exc:
        cli.exit(1, f"Could not run Lectio. {exc}\n")


if __name__ == "__main__":
    main()
