# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test 24 lists or one of your own. Export key-free prompts or score saved replies."""

import locate as study
import locate_report as report
import resolve_check as cli
from rerank import fingerprint


def main(argv=None):
    p = cli.arguments(__doc__)
    p.add_argument(
        "--case",
        nargs=4,
        metavar=("NAME", "ALIAS", "REPLACEMENT", "NEIGHBOR"),
        help="Use four distinct names. NAME and ALIAS refer to the same person.",
    )
    p.add_argument(
        "--row",
        type=int,
        choices=(1, 2),
        help="Choose which row changes in your own list.",
    )
    a = cli.parse(p, argv)
    if not a.out:
        p.error("Choose an output path with --out.")
    if a.row and not a.case:
        p.error("Use --row with --case.")
    cases = [study.case(a.case, row=a.row or 1)] if a.case else None
    groups = study.groups(cases)
    saved = cli.collect(a, study, groups, list(report.items(cases)))
    if saved is None:
        return 0
    grid, raw, settings = saved
    import locate_reader

    scores = report.analyze(grid, cases)
    scores["questions"] = fingerprint(groups)
    n = len(cases) if cases else study.SIZE
    s = scores["exact"]
    print("Correct copies", len(s["copies"]["correct"]), "/", 2 * n)
    print("Correct comparisons", len(s["comparisons"]["correct"]), "/", 6 * n)
    for k, m in s["methods"].items():
        print(
            k,
            len(m["correct"]),
            "/",
            n * 8,
            "correct,",
            len(m["complete"]),
            "/",
            n,
            "complete lists,",
            len(m["wrong_copy"]),
            "correct with the wrong name",
        )
    return cli.save(
        a, scores, locate_reader.private(grid, scores, cases), raw, settings
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
