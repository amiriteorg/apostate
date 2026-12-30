# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained results reader with no copied paper or question text."""

from opposite_reader import render
from protocol import ROOT
from research.passages import verify

HERE = ROOT / "research/passages"


def published():
    data = verify.load(HERE)
    # The full shortlist stays in the downloadable report.
    for group in ("all", "known"):
        for rows in data["rankings"][group].values():
            for row in rows:
                del row[2:]
    return render("passages.html.in", {"report": data, "names": verify.NAMES})
