# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the partner swaps locally, export prompts or score saved replies offline."""

import pairs as study
import pairs_report as report
import resolve_check as cli
from rerank import fingerprint


def main(argv=None):
    p = cli.arguments(__doc__)
    target = p.add_mutually_exclusive_group()
    target.add_argument(
        "--question",
        metavar="ID",
        help="Replay one published question in 16 prompts, for example pairs-01-1.",
    )
    target.add_argument(
        "--case",
        nargs=4,
        metavar=("A", "B", "C", "D"),
        help="Test your own four names. Pair AB and CD, then AD and CB.",
    )
    a = cli.parse(p, argv)
    if not a.out:
        p.error("Choose an output path with --out.")
    cases = [study.case(a.case)] if a.case else None
    sample = report.Sample(cases, question=a.question)
    groups = sample.groups
    saved = cli.collect(a, study, groups, list(sample.items()))
    if saved is None:
        return 0
    grid, raw, settings = saved
    import pairs_reader

    scores = report.analyze(grid, sample)
    scores["questions"] = fingerprint(groups)
    n = len(sample.cases) * len(sample.questions)
    s = scores["exact"]
    for word in study.ASK:
        row = s[word]
        print(
            word,
            len(row["correct"]),
            "/",
            n * 8,
            "answers right,",
            len(row["complete"]),
            "/",
            n,
            "complete questions,",
            len(row["swap"]["both"]),
            "/",
            n * 4,
            "partner changes followed",
        )
    print(
        "Line wording gained",
        len(s["changes"]["gained"]),
        "complete questions and lost",
        len(s["changes"]["lost"]),
    )
    return cli.save(
        a, scores, pairs_reader.private(grid, scores, sample), raw, settings
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
