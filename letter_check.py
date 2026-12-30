# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try the label audit on your own yes/no question or the full set of 864 prompts."""

import letter_report as report
import letters as study
import resolve_check as cli
from protocol import SYSTEM
from rerank import fingerprint


def personal(question):
    if not question.strip():
        raise ValueError("Supply a nonempty yes/no question.")
    return {
        f"ask-{code}-{order}": [(study.ask(question, code, order), None)]
        for code in study.CODES
        for order in study.ORDERS
    }


def prompts(question):
    for col, rows in personal(question).items():
        text = rows[0][0]
        yield {
            "id": f"{col}-{fingerprint([SYSTEM, text])[:16]}",
            "system": SYSTEM,
            "prompt": text,
        }


def audit(grid):
    meanings = {
        col: report.decode(group[0], col.split("-")[1]) for col, group in grid.items()
    }

    def outcome(a, b):
        if not a or not b:
            return "invalid"
        return "agree" if a == b else "flip"

    return {
        "meaning": meanings,
        "mapping": {
            o: outcome(meanings["ask-a-" + o], meanings["ask-b-" + o])
            for o in study.ORDERS
        },
        "direct": {
            c + "-" + o: outcome(
                meanings["ask-" + c + "-" + o], meanings["ask-plain-" + o]
            )
            for c in ("a", "b")
            for o in study.ORDERS
        },
        "order": {
            c: outcome(meanings[f"ask-{c}-yn"], meanings[f"ask-{c}-ny"])
            for c in study.CODES
        },
    }


def main(argv=None):
    p = cli.arguments(__doc__)
    p.add_argument(
        "--ask", help="Audit six forms of a single question. No answer key needed."
    )
    a = cli.parse(p, argv)
    if not a.out:
        p.error("Choose an output path with --out.")
    custom = a.ask is not None
    groups = personal(a.ask) if custom else study.groups()
    items = list(prompts(a.ask) if custom else report.items())
    saved = cli.collect(a, study, groups, items)
    if saved is None:
        return 0
    grid, data, settings = saved
    import letter_reader

    if custom:
        scores = audit(grid)
        for k, v in scores["meaning"].items():
            print(k, v or "invalid")
        print("Agreement alone cannot establish correctness.")
        page = letter_reader.personal(a.ask, grid)
    else:
        runs = report.split(grid)
        scores = report.score(runs)
        scores["folded"] = report.score(runs, folded=True)["scores"]
        s = scores["scores"]
        print(
            "Meaning changed with the mapping",
            len(s["original"]["mapping"]["flips"]),
            "/ 192",
        )
        for code in study.CODES:
            values = s["plain" if code == "plain" else "original"][code]
            print(code, "complete lists", len(values["complete"]), "/ 24")
        page = letter_reader.private(runs, scores)
    scores["questions"] = fingerprint(groups)
    return cli.save(a, scores, page, data, settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
