# SPDX-License-Identifier: AGPL-3.0-or-later
"""Estimate the cost in local time and RAM of repeating this specific Gemma check."""

import argparse
import json
import sys
from pathlib import Path

from study import HERE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compute"))
import budget

estimate = budget.estimate
available = budget.available
HEADROOM = budget.HEADROOM


def measurements(full_cache):
    if not full_cache:
        return json.loads((HERE / "gemma-cost.json").read_bytes())

    from timing import audit

    replay = audit(HERE / "swa-full.jsonl", full=True)
    if not replay["pursue"]:
        raise ValueError(
            "Full cache trial missed its criteria. Use the original estimate."
        )
    return {"total_ms": replay["wall_ms"][1], "peak_rss_kib": replay["peak_rss_kib"][1]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    budget.arguments(p)
    p.add_argument(
        "--full-cache",
        action="store_true",
        help="Use the measured --swa-full replay if it passed",
    )
    a = p.parse_args()
    try:
        usage = measurements(a.full_cache)
    except ValueError as exc:
        p.error(str(exc))
    description = "Gemma 4 31B QAT · " + (
        "full cache (--swa-full)" if a.full_cache else "original settings"
    )
    return budget.report(p, a, usage, 160, description)


if __name__ == "__main__":
    raise SystemExit(main())
