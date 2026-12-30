# SPDX-License-Identifier: AGPL-3.0-or-later
"""Show the paired outcomes without embedding any third-party question text."""

import json

from opposite_reader import render
from protocol import ROOT
from research.paper256 import verify

HERE = ROOT / "research/paper256"


def published():
    report = verify.load(HERE)
    rows = (ROOT / "research/paper/papers.jsonl").read_bytes().splitlines()
    keywords = {
        r["row"]: json.loads(rows[r["row"]])["query"]
        for r in report["cases"]["keywords"]
    }
    return render(
        "paper256.html.in",
        {"results": report, "names": verify.NAMES, "keywords": keywords},
    )
