# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a reader for paired gains and losses without distributing the text."""

from opposite_reader import render
from protocol import ROOT
from research.shortlist import verify

HERE = ROOT / "research/shortlist"


def published():
    data = verify.load(HERE)
    # Keep ranks and first results. Full lists are available in results.json.
    data["gate"] = [row[0] for row in data["gate"]]
    for rows in data["runs"].values():
        for row in rows:
            del row[2:]
    return render("shortlist.html.in", data)
