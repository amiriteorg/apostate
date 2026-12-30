# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask two questions locally, export a test or score saved replies offline."""

from pathlib import Path

import name_report
import partial_or
import resolve_check as cli
import rule_check
import step_report as report
import steps


def questions(topic=None, custom=None):
    return rule_check.questions(topic, custom, steps)


def examples(topic=None, custom=None):
    return rule_check.examples(topic, custom, steps)


def ask(record, person, claim, a, b, generate):
    """Decide a claim from two fresh chats. No keys, parser or direct verdict."""
    if (
        not all(partial_or.line(x) for x in (record, person, a, b))
        or a.casefold().rstrip(".") == b.casefold().rstrip(".")
        or claim not in ("A", "B")
    ):
        raise ValueError(
            "Provide a record, a name, A or B and two different predicates."
        )
    predicate = a if claim == "A" else b
    _, rule, entry = steps.prompts(record, f"{person} {predicate}", (a, b))
    calls = [{"prompt": text, "reply": generate(text)} for text in (rule, entry)]
    r, e = (name_report.reply(c["reply"]) for c in calls)
    return {
        "answer": steps.decide(r, e, claim),
        "rule": r,
        "entry": e,
        "claim": claim,
        "calls": calls,
    }


def main(argv=None):
    p = cli.arguments(__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--topic", type=int, metavar="1..24", help="Run just 36 prompts."
    )
    source.add_argument(
        "--case",
        type=Path,
        help="A JSON list of topic, claim and alternative, without names.",
    )
    source.add_argument(
        "--ask",
        nargs=5,
        metavar=("RECORD", "PERSON", "A_OR_B", "LABEL_A", "LABEL_B"),
        help="Use two fresh local chats for one claim.",
    )
    a = cli.parse(p, argv)
    if a.ask:
        if not a.model or a.resume or a.out:
            p.error("Use --ask alone with a local model.")
        return cli.ask_local(a, ask, steps.LIMIT)
    if not a.out:
        p.error("Choose an output path with --out.")
    custom = rule_check.personal(a.case) if a.case else None
    groups = questions(a.topic, custom)
    saved = cli.collect(a, steps, groups, list(examples(a.topic, custom)))
    if saved is None:
        return 0
    run, data, settings = saved
    from step_reader import private

    scores = report.score(run, 1 if custom else a.topic)
    n = len(next(iter(groups.values())))
    for k in ("direct", "combined"):
        s = scores[k]
        print(
            k,
            len(s["correct"]),
            "/",
            12 * n,
            "listed changes",
            len(s["listed"]),
            "/",
            n,
            "alias changes",
            len(s["alias"]),
            "/",
            n,
            "guesses",
            len(s["guesses"]),
        )
    for label in (
        "rule",
        "entry",
        "both",
        "gains",
        "losses",
        "new_guesses",
        "new_invalid",
    ):
        print(label, len(scores[label]))
    page = private(run, scores, a.topic, custom, local=bool(a.model))
    return cli.save(a, scores, page, data, settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
