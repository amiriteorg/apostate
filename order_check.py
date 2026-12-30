# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try the held-out order study on any local model or a file of saved replies."""

import order_report
import order_study as study
import resolve_check as cli
from rerank import fingerprint


def main(argv=None):
    p = cli.arguments(__doc__)
    a = cli.parse(p, argv)
    if not a.out:
        p.error("Choose an output path with --out.")
    groups = {**study.groups(), **study.checks()}
    saved = cli.collect(a, study, groups, list(order_report.items()))
    if saved is None:
        return 0
    run, data, settings = saved
    s = order_report.score(run)
    s["questions"] = fingerprint(study.evaluation())
    from order_reader import private

    page = private(run, s)
    print("All four correct", len(s["patterns"]["correct"]), "/ 192")
    print("Correct on nonmatching rows with YES first", len(s["yn"]), "/ 144")
    print("Correct on nonmatching rows with NO first", len(s["ny"]), "/ 144")
    print("Option flips", len(s["flips"]), "/ 384")
    print("Arithmetic", len(s["sum"]), "/ 48")
    print("Copies", len(s["copy"]), "/ 24")
    return cli.save(a, s, page, data, settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
