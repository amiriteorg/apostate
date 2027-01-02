# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · compare wording, answer limits, formats and paired questions."""

import argparse
import http.client
import json
import re
import sys
import zipfile
from pathlib import Path

import crosscheck
import forms as formats
import lectio as l
import position
import ranking
import retention
import score_lectio as score
import verify_lectio
from lectio import check, ex

import pairs
import wording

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
    "forms.py",
    "forms_study.py",
    "forms_reader.py",
    "forms.jsonl",
    "forms-checks.json",
    "forms-scores.json",
    "FORMS.md",
    "JSON.md",
    "pairs.py",
    "pairs_study.py",
    "pairs_reader.py",
    "collect_pairs.py",
    "pairs.jsonl",
    "pairs-checks.json",
    "pairs-scores.json",
    "PAIRS.md",
    "BOTH.md",
    "BARE.md",
    "RETENTION.md",
    "RECHECK.md",
    "PRESERVED.md",
    "retention.py",
    "retention_study.py",
    "retention_reader.py",
    "retention_recheck.py",
    "retention-recheck.json",
    "retention.jsonl",
    "retention-checks.json",
    "retention-scores.json",
    "REPLICATE.md",
    "REPEATED.md",
    "replication.jsonl",
    "replication-checks.json",
    "replication-scores.json",
    "replication-recheck.json",
    "POSITION.md",
    "position.py",
    "position_reader.py",
    "position.jsonl",
    "position-checks.json",
    "position-scores.json",
    "WORDING.md",
    "WORDING_RESULTS.md",
    "wording.py",
    "wording_reader.py",
    "wording.jsonl",
    "wording-checks.json",
    "wording-scores.json",
    "RANKING.md",
    "RANKING_RESULTS.md",
    "RANKING_CACHE.md",
    "ranking_cache.py",
    "ranking-cache.json",
    "ranking-prefill.txt",
    "ranking-interrupted.json",
    "ORDER_GUARD.md",
    "order_guard.py",
    "ranking.py",
    "ranking_reader.py",
    "ranking.jsonl",
    "ranking-checks.json",
    "ranking-scores.json",
    "STABILITY.md",
    "STABILITY_RESULTS.md",
    "stability.py",
    "stability_reader.py",
    "stability.jsonl",
    "stability-checks.json",
    "stability-scores.json",
    "CHECKPOINTS.md",
    "CHECKPOINTS_RESULTS.md",
    "SPLIT.md",
    "checkpoints.py",
    "checkpoint_reader.py",
    "checkpoints.jsonl",
    "checkpoints-checks.json",
    "checkpoints-interrupted.json",
    "checkpoints-scores.json",
    "checkpoints-split.json",
    "CROSSCHECK.md",
    "CROSSCHECK_RESULTS.md",
    "crosscheck.py",
    "crosscheck_reader.py",
    "crosscheck_study.py",
    "crosscheck.jsonl",
    "crosscheck-checks.json",
    "crosscheck-interrupted.json",
    "crosscheck-scores.json",
    "bare.py",
    "bare_study.py",
    "bare.jsonl",
    "bare-checks.json",
    "bare-scores.json",
    "elements.py",
    "elements.jsonl",
    "elements-scores.json",
    "collect_elements.py",
    "element_study.py",
    "element_reader.py",
    "ELEMENTS.md",
    "PREFIX.md",
    "prefix.py",
    "prefix.jsonl",
    "FIELDS.md",
    "field_names.py",
    "fields.jsonl",
    "smol-pin.json",
    "smol-pilot.jsonl",
    "smol-replay.json",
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
        set(receipt)
        == {
            *FILES,
            "index.html",
            "muse.html",
            "budget.html",
            "forms.html",
            "elements.html",
            "pairs.html",
            "retention.html",
            "replication.html",
            "position.html",
            "wording.html",
            "ranking.html",
            "stability.html",
            "checkpoints.html",
            "crosscheck.html",
        },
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
    import bare_study
    import budget_study
    import check_muse
    import crosscheck_study
    import element_study
    import forms_study
    import pairs_study
    import ranking_cache
    import retention_recheck
    import retention_study
    import stability

    import checkpoints

    _, muse = check_muse.verify()
    _, budget = budget_study.verify()
    _, repeat = budget_study.verify(replication=True)
    tasks, pair_report = pairs_study.verify()
    places, ranked = ranking.verify()
    studies = {}
    for seed, name in retention.STUDIES.items():
        rows, stats = retention_study.verify(seed)
        studies[name] = (stats, retention_recheck.verify(rows, seed))
    return {
        **verify_lectio.verify(),
        "muse": muse,
        "budget": budget,
        "equations": repeat,
        "forms": forms_study.verify()[1],
        "elements": element_study.verify()[1],
        "pairs": pair_report,
        "retention": studies,
        "position": position.verify()[1],
        "wording": wording.verify()[1],
        "ranking": ranked,
        "ranking_cache": ranking_cache.verify(places)["result"],
        "stability": stability.verify()[1],
        "checkpoints": checkpoints.verify()[1],
        "crosscheck": crosscheck_study.verify()[1],
        "bare": bare_study.verify(tasks, pair_report)[1],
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


def requests(seed, budget=False, *, suite=None):
    if suite == "elements":
        from elements import inputs

        check(seed is None, "The 33 elements are fixed. Omit --seed")
        return inputs()
    check(type(seed) is int, "Expected an integer seed")
    if suite == "bare":
        from bare import panel

        return panel(seed)
    if suite == "pairs":
        return pairs.panel(seed)
    if suite == "retention":
        return retention.panel(seed)
    if suite == "position":
        return position.panel(seed)
    if suite == "wording":
        return wording.panel(seed)
    if suite == "ranking":
        return ranking.panel(seed)
    if suite == "forms":
        return formats.panel(seed)
    if budget or suite == "budget":
        from budget import panel

        return panel(seed)
    check(suite is None, "Unknown test")
    return questions(seed)


def prompts(seed, **options):
    return [{**identity(q), "prompt": q["prompt"]} for q in requests(seed, **options)]


def example(arm, seed, *, budget=False, suite=None):
    field = arm
    if suite == "retention":
        check(
            arm in ("muse", "iconoclast", "off") and seed in retention.STUDIES,
            "Use muse, iconoclast or off at seed 111 or 112 with --retention",
        )
        source = retention.STUDIES[seed] + ".jsonl"
    elif suite == "position":
        check(
            arm == "ora" and seed == position.SEED,
            "Use ora at seed 114 with --position",
        )
        source = "position.jsonl"
    elif suite == "ranking":
        check(
            arm in ranking.ARMS and seed == ranking.SEED,
            "Use ora or gsq at seed 118 with --ranking",
        )
        source = "ranking.jsonl"
    elif suite == "wording":
        check(
            arm in wording.ARMS and seed == wording.SEED,
            "Use ora or gsq at seed 116 with --wording",
        )
        source = "wording.jsonl"
    elif suite == "bare":
        import bare_study

        check(
            arm == "gemma" and seed == pairs.SEED, "Use gemma with --bare at seed 109"
        )
        records = bare_study.example()
        source = None
    elif suite == "pairs" or arm in pairs.ARMS:
        check(
            suite == "pairs" and arm in pairs.ARMS and seed == pairs.SEED,
            "Use ora, gsq or gemma with --pairs at seed 109",
        )
        source = "pairs.jsonl"
    elif arm == "smol":
        check(
            (suite, seed) in (("forms", 108), ("elements", None)),
            "Use smol with --forms at seed 108 or --elements",
        )
        source = "smol-pilot.jsonl" if suite == "forms" else "elements.jsonl"
        field = "reply"
    elif arm in l.ARMS:
        check(
            not budget and suite is None and seed in l.SEEDS, "Wrong sample for " + arm
        )
        source = "results.jsonl"
    else:
        check(
            suite != "elements" and seed == (formats.SEED if suite == "forms" else 101),
            "Wrong sample for " + arm,
        )
        source = (
            "forms.jsonl"
            if suite == "forms"
            else "budget.jsonl"
            if budget or suite == "budget"
            else "muse.jsonl"
        )
    if source is not None:
        records = ex.lines(l.read(source))
    return [
        {
            **identity(q),
            "seed": seed,
            "model": arm,
            "text": q[field]["text"],
            "finish": q[field]["finish"],
        }
        for q in records
        if source != "results.jsonl" or q["seed"] == seed
    ]


def validate(q, r):
    check(
        all(r.get(k) == v for k, v in identity(q).items()),
        "Changed question or budget " + code(q),
    )
    ex.digit(r)


def evaluate(seed, replies, against=None, *, budget=False, suite=None):
    rows = requests(seed, budget, suite=suite)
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
            if not (budget or suite):
                q[arm].update(score.grade(q, r))
    if suite == "elements":
        from element_study import measure
    elif suite == "retention":
        from retention_study import measure
    elif suite == "position":
        from position import measure
    elif suite == "wording":
        from wording import measure
    elif suite == "ranking":
        from ranking import measure
    elif suite in ("pairs", "bare"):
        from pairs_study import measure
    elif suite == "forms":
        from forms_study import measure
    elif budget or suite == "budget":
        from budget_study import measure
    else:
        measure = score.measure
    return rows, measure(rows, list(sources))


def format_note(rows, arm):
    """Count each response once, including a full reply used for two grades."""
    cut = sum(q[arm]["finish"] == "length" for q in rows)
    stopped = sum(q[arm]["finish"] == "stop" and not q[arm]["valid"] for q in rows)
    if not (cut or stopped):
        return ""
    return f"{cut} cut off at the token limit, {stopped} stopped with the wrong format. Both count as wrong."


def run(args):
    addr = trial.local(args.url)
    qs = requests(
        args.seed, getattr(args, "budget", False), suite=getattr(args, "suite", None)
    )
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
    probe = sub.add_parser(
        "cache", help="compare eight replies on one local llama.cpp slot"
    )
    probe.add_argument(
        "file", type=Path, nargs="?", help="UTF-8 prompt file. Defaults to race 12."
    )
    probe.add_argument("--url", default=trial.URL)
    probe.add_argument(
        "--allow-miss",
        action="store_true",
        help="keep a repeat even if the server reused zero tokens",
    )
    probe.add_argument(
        "--json", action="store_true", help="include all eight raw replies"
    )
    cp = sub.add_parser(
        "checkpoints", help="replay the study or compare two cache reports offline"
    )
    cp.add_argument("on", type=Path, nargs="?")
    cp.add_argument("off", type=Path, nargs="?")
    cp.add_argument("--json", action="store_true")
    cp.add_argument(
        "--check-fresh",
        action="store_true",
        help="with two reports, exit 3 if fresh replies changed or 4 if inconclusive",
    )
    cross = sub.add_parser(
        "crosscheck", help="compare the same model edit at two serving settings"
    )
    cross.add_argument(
        "folder", type=Path, nargs="?", help="local runs or omit to replay the study"
    )
    cross.add_argument(
        "--run", choices=crosscheck.CELLS, help="collect one condition in both orders"
    )
    cross.add_argument("--url", help="local llama-server for --run")
    cross.add_argument(
        "--seed",
        type=int,
        help="new sample for local collection, scoring or prompt export",
    )
    cross.add_argument(
        "--prompts", action="store_true", help="export questions without keys"
    )
    cross.add_argument("--json", action="store_true", help="include all changed IDs")
    cross.add_argument("--html", type=Path, help="save a standalone report")
    diff = sub.add_parser(
        "cache-diff", help="show the study or compare two saved cache probes offline"
    )
    diff.add_argument("base", type=Path, nargs="?")
    diff.add_argument("trial", type=Path, nargs="?")
    diff.add_argument(
        "--expect", help="exact answer for two files, ignoring outer whitespace"
    )
    diff.add_argument("--json", action="store_true")
    diff.add_argument(
        "--check",
        action="store_true",
        help="exit 3 for repeated loss or 4 if inconclusive",
    )
    out = sub.add_parser("prompts", help="export prompts without solutions")
    demo = sub.add_parser("example", help="export one published run")
    demo.add_argument(
        "arm", choices=(*l.ARMS, "muse", "iconoclast", "off", "smol", *pairs.ARMS)
    )
    demo.add_argument(
        "--seed",
        type=int,
        choices=(
            *l.SEEDS,
            101,
            formats.SEED,
            108,
            pairs.SEED,
            *retention.STUDIES,
            position.SEED,
            wording.SEED,
            ranking.SEED,
        ),
    )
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
        suite = parser.add_mutually_exclusive_group()
        for name, help_text in (
            ("budget", "compare answer limits on balances and rooms"),
            ("forms", "compare plain integers and JSON on the same 48 questions"),
            ("pairs", "ask two questions per scenario in plain text and JSON"),
            ("position", "move one fact in 12 races without changing the answer"),
            ("wording", "reverse the final comparison in 12 races"),
            ("ranking", "compare three separate replies with one finish order"),
            (
                "retention",
                "check whether an edit keeps correct answers and complete pairs",
            ),
            ("bare", "repeat the paired test with an explicit request for raw JSON"),
            ("elements", "ask for atomic numbers and proton counts on 33 elements"),
        ):
            suite.add_argument(
                "--" + name,
                dest="suite",
                action="store_const",
                const=name,
                help=help_text,
            )
    for parser in (ask, grade):
        parser.add_argument("--against", type=Path)
        parser.add_argument("--html", type=Path)
        parser.add_argument(
            "--json",
            action="store_true",
            help="print scores and case IDs for retention, position, wording or ranking",
        )
        parser.add_argument(
            "--check",
            action="store_true",
            help="check the trial with --ranking or --retention --against. Exit 3 for regression or 4 for insufficient evidence",
        )
    a = cli.parse_args()
    try:
        if a.action == "crosscheck":
            import crosscheck_reader

            return crosscheck_reader.run(a)
        if a.action == "checkpoints":
            import checkpoint_reader

            return checkpoint_reader.run(a)
        if a.action == "cache-diff":
            import stability

            if a.base is None and a.expect is None and not a.check:
                import stability_reader

                rows, stats = stability.verify()
                if a.json:
                    print(json.dumps(stats))
                else:
                    stability_reader.compare(rows, stats)
                return
            check(
                a.trial and a.expect,
                "Provide two probe files and --expect, or no arguments to replay the study",
            )
            return stability.compare_files(a)
        if a.action == "cache":
            import ranking_cache

            return ranking_cache.local_probe(
                trial.local(a.url), a.file, a.json, allow_miss=a.allow_miss
            )
        if a.action:
            default = {
                None: ex.SEED,
                "budget": 101,
                "forms": formats.SEED,
                "pairs": pairs.SEED,
                "retention": retention.SEED,
                "position": position.SEED,
                "wording": wording.SEED,
                "ranking": ranking.SEED,
                "bare": pairs.SEED,
                "elements": None,
            }[a.suite]
            if a.seed is None and a.action != "score":
                a.seed = default
                if a.action == "example":
                    if a.suite is None and a.arm not in l.ARMS:
                        a.seed = 101
                    elif a.arm == "smol" and a.suite == "forms":
                        a.seed = 108
        if a.action == "prompts":
            sys.stdout.buffer.write(ex.encode(prompts(a.seed, suite=a.suite)))
        elif a.action == "example":
            verify()
            sys.stdout.buffer.write(ex.encode(example(a.arm, a.seed, suite=a.suite)))
        elif a.action in ("score", "run"):
            if a.json:
                check(
                    a.suite in ("retention", "position", "wording", "ranking"),
                    "Use --json with --retention, --position, --wording or --ranking",
                )
            if a.check:
                check(
                    a.suite == "ranking" or (a.suite == "retention" and a.against),
                    "Use --check with --retention and --against, or with --ranking",
                )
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
                    evaluate(a.seed, prev, suite=a.suite)
                replies = run(a)
            else:
                replies = ex.lines(a.file.read_bytes())
                if a.seed is None:
                    a.seed = replies[0].get("seed", default) if replies else default
            rows, stats = evaluate(a.seed, replies, prev, suite=a.suite)
            arms = ["reference", "trial"] if prev is not None else ["trial"]
            if a.suite:
                if a.suite == "elements":
                    import element_reader as reader
                elif a.suite == "forms":
                    import forms_reader as reader
                elif a.suite in ("pairs", "bare"):
                    import pairs_reader as reader
                elif a.suite == "retention":
                    import retention_reader as reader
                elif a.suite == "position":
                    import position_reader as reader
                elif a.suite == "wording":
                    import wording_reader as reader
                elif a.suite == "ranking":
                    import ranking_reader as reader
                else:
                    import budget_reader as reader
                if a.json:
                    print(json.dumps({"seed": a.seed, **stats}, allow_nan=False))
                else:
                    reader.summary(a.seed, stats, arms)
            else:
                import show_lectio as reader

                summary(a.seed, stats, arms)
                for arm in arms:
                    if note := format_note(rows, arm):
                        print(arm, "·", note)

            if a.html:
                page = (
                    reader.page(rows, arms, a.seed)
                    if a.suite
                    else reader.page(rows, arms)
                )
                with a.html.open("xb") as f:
                    f.write(page)
            if a.check:
                status = (
                    ranking.decision(stats["scores"]["trial"])
                    if a.suite == "ranking"
                    else stats["decision"]
                )
                cli.exit({"pass": 0, "regression": 3, "insufficient": 4}[status])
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
        if not a.action or (a.action in ("score", "run") and not a.suite):
            print(
                "Whole scores the last digit of a valid full answer. Exact requires the full total."
            )
        if a.action is None:
            import budget_reader
            import element_reader
            import forms_reader
            from budget_study import PAIR

            import pairs_reader

            for name, seed in (("budget", 101), ("equations", 106)):
                budget_reader.summary(seed, report[name]["scores"], PAIR)
                print(
                    name.title(),
                    "predictions",
                    report[name]["predictions"] or "withheld",
                )
            forms_reader.summary(formats.SEED, report["forms"], PAIR)
            print("Forms predictions", report["forms"]["predictions"] or "withheld")
            element_reader.summary(
                None, {"reply": report["elements"]["scores"]}, ["reply"]
            )
            print(
                "Element predictions", report["elements"]["predictions"] or "withheld"
            )
            print(
                "Prefix predictions",
                report["elements"]["prefix"]["predictions"] or "withheld",
            )
            print(
                "Field predictions",
                report["elements"]["fields"]["predictions"] or "withheld",
            )
            result = report["pairs"]
            pairs_reader.summary(pairs.SEED, result["scores"], pairs.ARMS)
            print("Pair predictions", result["predictions"] or "withheld")
            follow = report["bare"]
            for name in ("original", "unwrapped", "bare"):
                c = follow[name]
                print(
                    f"Gemma {name} · {c['valid']}/48 valid · {c['right']}/48 right · {c['solved']}/24 pairs solved"
                )
            print("Bare JSON predictions", follow["predictions"] or "withheld")
            import retention_reader

            for seed, name in retention.STUDIES.items():
                stats, recheck = report["retention"][name]
                retention_reader.summary(seed, stats, ("muse", "iconoclast"))
                print(retention_reader.repeat_summary(recheck))
            import position_reader

            order = report["position"]
            position_reader.summary(position.SEED, order["scores"], ["ora"])
            print("Fact order predictions", order["predictions"] or "withheld")
            import wording_reader

            wording_reader.summary(wording.SEED, report["wording"], wording.ARMS)
            import ranking_reader

            ranking_reader.summary(ranking.SEED, report["ranking"], ranking.ARMS)
            print(ranking_reader.cache_summary(report["ranking_cache"]))
            import stability_reader

            stability_reader.summary(report["stability"])
            import checkpoint_reader

            checkpoint_reader.summary(report["checkpoints"])
            import crosscheck_reader

            crosscheck_reader.summary(report["crosscheck"])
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
