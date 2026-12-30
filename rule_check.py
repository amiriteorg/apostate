# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether a model can distinguish a conflict from a missing fact. Nothing is sent."""

from pathlib import Path

import resolve_check as cli
import resolve_report as base
import rule_report as report
import rules
from protocol import SYSTEM
from rerank import fingerprint, read


def personal(path):
    data = read(path)
    if (
        not isinstance(data, list)
        or len(data) != 3
        or any(
            not isinstance(x, str) or not x.strip() or len(x.splitlines()) != 1
            for x in data
        )
        or data[1].strip().rstrip(".").casefold()
        == data[2].strip().rstrip(".").casefold()
    ):
        raise ValueError(
            "Provide a JSON list with a topic and two distinct predicates."
        )
    return [x.strip() for x in data]


def case_id(i, custom, prefix="rules"):
    return prefix + "-" + (fingerprint(custom)[:16] if custom else f"{i + 1:02d}")


def questions(topic=None, custom=None, study=rules):
    if custom:
        if topic is not None:
            raise ValueError("Choose either a topic or a personal case.")
        return study.groups([custom])
    keep = base.indices(topic)
    return {col: [rows[i] for i in keep] for col, rows in study.groups().items()}


def examples(topic=None, custom=None, study=rules):
    for col, rows in questions(topic, custom, study).items():
        version, side, slot, *probe = col.split("-")
        for i, (prompt, key) in zip(
            base.indices(1 if custom else topic), rows, strict=True
        ):
            cid = case_id(i, custom, study.HERE.name)
            state = study.STATES[(int(slot) - 1 + i) % 3]
            yield {
                "id": f"{cid}-{col}",
                "case_id": cid,
                "pair_id": f"{cid}-{side}-{state}",
                "side": side,
                "state": state,
                "version": version,
                **({"probe": probe[0]} if probe else {}),
                "protocol": study.FORMAT,
                "system": SYSTEM,
                "prompt": prompt,
                "expected": key,
            }


def main(argv=None):
    p = cli.arguments(__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--topic", type=int, metavar="1..24", help="Run just 24 prompts."
    )
    source.add_argument(
        "--case",
        type=Path,
        help="A JSON list of topic, claim and alternative, without names.",
    )
    a = cli.parse(p, argv)
    if not a.out:
        p.error("Choose an output path with --out.")
    custom = personal(a.case) if a.case else None
    groups = questions(a.topic, custom)
    saved = cli.collect(a, rules, groups, list(examples(a.topic, custom)))
    if saved is None:
        return 0
    from rule_reader import private

    run, data, settings = saved
    topic = 1 if custom else a.topic
    scores = report.score(run, topic)
    n = len(base.indices(topic))
    for k in report.METHODS:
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
    page = private(run, scores, a.topic, custom, local=bool(a.model))
    return cli.save(a, scores, page, data, settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
