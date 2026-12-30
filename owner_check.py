# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check each row locally or score a set of independent replies offline."""

from pathlib import Path

import owner_report as report
import owners
import resolve_check as cli
import row_check
import rows
import rule_check


def questions(topic=None, custom=None):
    return rule_check.questions(topic, custom, owners)


def examples(topic=None, custom=None):
    return row_check.examples(topic, custom, owners)


def ask(topic, person, alias, first, a, second, b, generate):
    """Ask two fresh questions. Never use the exact lookup to alter either reply."""
    row, expected = row_check.example_record(topic, person, alias, first, a, second, b)
    qs = owners.prompts(row, "listed")
    calls = [{"prompt": qs[k], "reply": generate(qs[k])} for k in ("check1", "check2")]
    votes = [report.word(call["reply"], ("YES", "NO")) for call in calls]
    source = owners.select(*votes)
    return {
        "answer": None if source == "CONFLICT" else source,
        "conflict": source == "CONFLICT",
        "votes": votes,
        "reference": expected,
        "agrees": source == expected,
        "claims": [
            {
                "label": x,
                "model": rows.verdict(source, row["labels"], x),
                "reference": rows.verdict(expected, row["labels"], x),
            }
            for x in row["claims"]
        ],
        "calls": calls,
    }


def main(argv=None):
    p = cli.arguments(__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--topic", type=int, metavar="1..24", help="Run just 20 prompts."
    )
    source.add_argument(
        "--case", type=Path, help="A JSON list of topic and two distinct predicates."
    )
    source.add_argument(
        "--ask",
        nargs=7,
        metavar=("TOPIC", "PERSON", "ALIAS", "NAME1", "LABEL1", "NAME2", "LABEL2"),
        help="Check each owner in a fresh chat and compare with exact name lookup.",
    )
    a = cli.parse(p, argv)
    if a.ask:
        if not a.model or a.resume or a.out:
            p.error("Use --ask alone with a local model.")
        return cli.ask_local(a, ask, owners.LIMIT)
    if not a.out:
        p.error("Choose an output path with --out.")
    custom = rule_check.personal(a.case) if a.case else None
    groups = questions(a.topic, custom)
    saved = cli.collect(a, owners, groups, list(examples(a.topic, custom)))
    if saved is None:
        return 0
    run, data, settings = saved
    from owner_reader import private

    scores = report.score(run, a.topic, custom)
    n = len(next(iter(groups.values())))
    for k in report.METHODS:
        s = scores[k]
        print(k, "claims", len(s["correct"]), "/", 8 * n, "guesses", len(s["guesses"]))
    for k in report.SOURCES:
        m = scores[k + "_row"]
        print(
            k,
            "matched pairs",
            len(m["listed"]) + len(m["alias"]),
            "/",
            2 * n,
            "conflicts",
            len(m["conflict"]),
            "invalid",
            len(m["invalid"]),
        )
    page = private(run, scores, a.topic, custom, local=bool(a.model))
    return cli.save(a, scores, page, data, settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
