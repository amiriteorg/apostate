# SPDX-License-Identifier: AGPL-3.0-or-later
"""Estimate the cost in local time and RAM of repeating this specific Gemma check."""

import argparse
import json
import math
from pathlib import Path

from study import HERE

HEADROOM = 1.2


def available():
    path = Path("/proc/meminfo")
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return None


def estimate(usage, copies, hours, free):
    if (
        type(copies) is not int
        or copies < 1
        or not math.isfinite(hours)
        or hours <= 0
        or free is not None
        and (not math.isfinite(free) or free < 0)
    ):
        raise ValueError("Check run count, time window and available RAM")
    seconds = usage["total_ms"] / 1000
    peak = usage["peak_rss_kib"] / 2**20
    if not all(math.isfinite(x) and x > 0 for x in (seconds, peak)):
        raise ValueError("Invalid measured time or peak")
    return {
        "hours": copies * seconds / 3600,
        "max_runs": math.floor(hours * 3600 / seconds),
        "memory_gib": peak * HEADROOM,
        "over_time": copies * seconds > hours * 3600,
        "over_ram": free is not None and peak * HEADROOM > free,
    }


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
    p.add_argument(
        "--runs", type=int, default=1, help="number of sequential 160-call sweeps"
    )
    p.add_argument(
        "--hours", type=float, default=8, help="target local window in hours"
    )
    p.add_argument(
        "--available-gib",
        type=float,
        help="available RAM before loading, defaults to Linux MemAvailable",
    )
    p.add_argument(
        "--full-cache",
        action="store_true",
        help="Use the measured --swa-full replay if it passed",
    )
    a = p.parse_args()
    free = available() if a.available_gib is None else a.available_gib
    try:
        r = estimate(measurements(a.full_cache), a.runs, a.hours, free)
    except ValueError as exc:
        p.error(str(exc))
    print(
        "Gemma 4 31B QAT · "
        + ("full cache (--swa-full)" if a.full_cache else "original settings")
    )
    print(
        f"{160 * a.runs:,} Gemma calls, about {r['hours']:.2f} h on the measured CPU. "
        f"{r['max_runs']} full sweeps fit in {a.hours:g} h at the recorded rate."
    )
    print(
        f"Allow {r['memory_gib']:.1f} GiB for one engine (observed peak RSS plus 20%)."
    )
    if free is not None:
        print(f"Available before loading: {free:.1f} GiB.")
    if r["over_time"] or r["over_ram"]:
        print("Capacity review needed.")
        if r["over_time"]:
            print(
                f"Short by {r['hours'] - a.hours:.2f} hours on this machine at the measured rate. "
                f"Move {a.runs - r['max_runs']} full sweeps to another window or machine."
            )
        if r["over_ram"]:
            print(
                f"Short by {r['memory_gib'] - free:.2f} GiB of available RAM. "
                "Reserve a quiet window or use a larger host."
            )
        print(
            "If still blocked, report the shortfall before requesting external compute."
        )
        return 2
    if free is None:
        print(
            "Unknown memory availability. Supply --available-gib to complete the check."
        )
        return 1
    print("Fits the requested window and estimated RAM. No paid compute indicated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
