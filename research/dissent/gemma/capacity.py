# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plan sequential 54-request Dissent pilots including loading and warm-up."""

import argparse
import sys
from pathlib import Path

import audit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "compute"))
import budget


def measure(runs):
    batches = list(runs.values())
    first = batches[0]
    seconds = first["setup_s"] + first["warm_s"] + sum(b["seconds"] for b in batches)
    return {
        "total_ms": round(1000 * seconds),
        "peak_rss_kib": max(b["peak_kib"] for b in batches),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    budget.arguments(p)
    a = p.parse_args()
    runs = audit.load()
    return budget.report(
        p,
        a,
        measure(runs),
        sum(len(b["rows"]) for b in runs.values()),
        "Gemma 4 31B BF16 · including verification, loading and warm-up",
    )


if __name__ == "__main__":
    raise SystemExit(main())
