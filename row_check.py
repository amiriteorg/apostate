# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find the row first. Ask locally, export prompts or score saved replies."""

from pathlib import Path

import name_report
import partial_or
import resolve_check as cli
import resolve_report as base
import row_report as report
import rows
import rule_check
from protocol import SYSTEM


def questions(topic=None, custom=None):
    return rule_check.questions(topic, custom, rows)


def examples(topic=None, custom=None, study=rows):
    for col, group in rule_check.questions(topic, custom, study).items():
        probe, side, slot = col.split("-")
        for i, (prompt, key) in zip(
            base.indices(1 if custom else topic), group, strict=True
        ):
            cid = rule_check.case_id(i, custom, study.HERE.name)
            state = study.STATES[(int(slot) - 1 + i) % 2]
            yield {
                "id": cid + "-" + col,
                "case_id": cid,
                "pair_id": f"{cid}-{side}-{state}",
                "side": side,
                "state": state,
                "probe": probe,
                "protocol": study.FORMAT,
                "system": SYSTEM,
                "prompt": prompt,
                "expected": key,
            }


def reference(people, owners):
    """Look up a row by either exact spelling. Two matches are ambiguous."""
    matches = [str(i) for i, owner in enumerate(owners, 1) if owner in people]
    if len(matches) > 1:
        raise ValueError("Both rows refer to this person.")
    return matches[0] if matches else "NONE"


def example_record(topic, person, alias, first, a, second, b):
    if (
        not all(partial_or.line(x) for x in (topic, person, alias, first, second, a, b))
        or a.casefold().rstrip(".") == b.casefold().rstrip(".")
        or person == alias
        or first == second
        or len({s.casefold() for s in (person, alias, first, second)})
        != len({person, alias, first, second})
    ):
        raise ValueError(
            "Use two distinct names, two distinct owners and two different labels on single lines."
        )
    people = [person, alias]
    owners = [first, second]
    labels = [a, b]
    expected = reference(people, owners)
    row = {
        "rule": rows.heading(topic, person, alias),
        "people": people,
        "owners": owners,
        "labels": labels,
        "claims": labels,
    }
    return row, expected


def ask(topic, person, alias, first, a, second, b, generate):
    """The local model sees names and the topic only. Compare the labels here."""
    row, expected = example_record(topic, person, alias, first, a, second, b)
    labels = row["labels"]
    prompt = rows.prompts(row, "listed")["index"]
    reply = generate(prompt)
    choice = name_report.reply(reply)
    if choice not in ("1", "2", "NONE"):
        choice = None
    return {
        "answer": choice,
        "reference": expected,
        "agrees": choice == expected,
        "claims": [
            {
                "label": s,
                "model": rows.verdict(choice, labels, s),
                "reference": rows.verdict(expected, labels, s),
            }
            for s in labels
        ],
        "calls": [{"prompt": prompt, "reply": reply}],
    }


def main(argv=None):
    p = cli.arguments(__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--topic", type=int, metavar="1..24", help="Run just 28 prompts."
    )
    source.add_argument(
        "--case", type=Path, help="A JSON list of topic and two distinct predicates."
    )
    source.add_argument(
        "--ask",
        nargs=7,
        metavar=("TOPIC", "PERSON", "ALIAS", "NAME1", "LABEL1", "NAME2", "LABEL2"),
        help="Find the source in one local call and compare with exact name lookup.",
    )
    a = cli.parse(p, argv)
    if a.ask:
        if not a.model or a.resume or a.out:
            p.error("Use --ask alone with a local model.")
        return cli.ask_local(a, ask, rows.LIMIT)
    if not a.out:
        p.error("Choose an output path with --out.")
    custom = rule_check.personal(a.case) if a.case else None
    groups = questions(a.topic, custom)
    saved = cli.collect(a, rows, groups, list(examples(a.topic, custom)))
    if saved is None:
        return 0
    run, data, settings = saved
    from row_reader import private

    scores = report.score(run, a.topic, custom)
    n = len(next(iter(groups.values())))
    for k in report.METHODS:
        s = scores[k]
        print(
            k,
            "claims",
            len(s["correct"]),
            "/",
            8 * n,
            "pairs",
            len(s["listed"]) + len(s["alias"]),
            "/",
            4 * n,
            "guesses",
            len(s["guesses"]),
        )
    for label in ("invented", "missed", "wrong", "invalid"):
        print("index", label, len(scores["index_row"][label]))
    page = private(run, scores, a.topic, custom, local=bool(a.model))
    return cli.save(a, scores, page, data, settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
