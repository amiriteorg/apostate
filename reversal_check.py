# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask one question four ways, export a full test or score saved replies offline."""

import partial_or
import resolve_check as cli
import reversal
import reversal_report as report
import row_check
import rule_check


def questions(topic=None):
    return rule_check.questions(topic, study=reversal)


def examples(topic=None):
    for item in row_check.examples(topic, study=reversal):
        word, j, order = reversal.PROBES[item["probe"]]
        yield {
            **item,
            "fact_id": item["pair_id"] + "-" + str(j),
            "row": j,
            "word": word,
            "order": order,
        }


def ask(topic, person, alias, first, second, number, generate):
    names = person, alias, first, second
    if (
        number not in ("1", "2")
        or not all(partial_or.line(x) for x in (topic, *names))
        or person == alias
        or first == second
        or len(set(names)) != len({x.casefold() for x in names})
    ):
        raise ValueError(
            "Use two distinct names, two distinct owners and row 1 or 2 on single lines."
        )
    people, owners = [person, alias], [first, second]
    match = row_check.reference(people, owners) == number
    row = {"topic": topic, "people": people, "owners": owners, "reverse": False}
    calls = [
        {"prompt": text, "reply": generate(text)}
        for p, text in reversal.prompts(row, "listed").items()
        if reversal.PROBES[p][1] == int(number)
    ]
    words = [report.parse(c["reply"]) for c in calls]
    outcome = report.pattern(words, match)
    return {
        "answer": None if outcome == "invalid" else outcome,
        "reference": "YES" if match else "NO",
        "replies": words,
        "calls": calls,
    }


def main(argv=None):
    p = cli.arguments(__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--topic", type=int, metavar="1..24", help="Run just 32 prompts."
    )
    source.add_argument(
        "--ask",
        nargs=6,
        metavar=("TOPIC", "PERSON", "ALIAS", "OWNER1", "OWNER2", "ROW"),
        help="Check one row in four fresh chats with a local model.",
    )
    a = cli.parse(p, argv)
    if a.ask:
        if not a.model or a.resume or a.out:
            p.error("Use --ask alone with a local model.")
        return cli.ask_local(a, ask, reversal.LIMIT)
    if not a.out:
        p.error("Choose an output path with --out.")
    saved = cli.collect(a, reversal, questions(a.topic), list(examples(a.topic)))
    if saved is None:
        return 0
    run, data, settings = saved
    from reversal_reader import private

    s = report.score(run, a.topic)
    print("Four answers per fact")
    for kind, items in s["all"].items():
        print(kind, len(items))
    for method in report.CHECKS:
        for order in reversal.ORDERS:
            counts = s[method + "_" + order]
            print(
                method,
                order,
                "mistakes caught",
                len(counts["caught"]),
                "correct flagged",
                len(counts["flagged"]),
            )
    page = private(run, s, a.topic, local=bool(a.model))
    s["study"] = report.identity(a.topic)
    return cli.save(a, s, page, data, settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
