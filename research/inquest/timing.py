# SPDX-License-Identifier: AGPL-3.0-or-later
"""Separate cache experiments. See CACHE.md and CACHE-REPLAY.md."""

import argparse
import json
import re
import time
from pathlib import Path

import gemma
from evidence import validate
from study import HERE, questions


def compare(original, replay, before, after, count=20):
    if any(type(rss) is not int or rss <= 0 for rss in (before, after)):
        raise ValueError("Invalid memory reading")
    control = original[:count]
    if len(control) != count or [r["key"] for r in control] != [
        r["key"] for r in replay
    ]:
        raise ValueError("Check replay order")

    def total(rows, field):
        return round(sum(r[field] for r in rows), 3)

    changed = [
        a["key"]
        for a, b in zip(control, replay, strict=True)
        if (a["text"], a["stop"]) != (b["text"], b["stop"])
    ]
    same = count - len(changed)
    a, b = total(control, "wall_ms"), total(replay, "wall_ms")
    return {
        "same": same,
        "changed": changed,
        "wall_ms": [a, b],
        "prefill_ms": [total(s, "prefill_ms") for s in (control, replay)],
        "cached": [total(s, "cached") for s in (control, replay)],
        "peak_rss_kib": [before, after],
        "pursue": same == count and b <= 0.8 * a and after <= 1.1 * before,
    }


def replay(path, pid, out, count=20):
    if out.exists():
        raise FileExistsError(out)
    proc = Path(f"/proc/{pid}")
    args = (proc / "cmdline").read_bytes().decode().split("\0")
    if str(path) not in args or "--swa-full" not in args:
        raise ValueError("Expected the dedicated full-cache engine")
    # Match the original unrelated warm-up. Exclude it from both timings.
    gemma.generate(path, "Reply with the single word GREEN. Do not explain.")
    with out.open("x") as f:
        for key, prompt in list(questions())[:count]:
            t = time.monotonic()
            reply = gemma.generate(path, prompt)
            row = {
                "key": key,
                **reply,
                "wall_ms": round(1000 * (time.monotonic() - t), 3),
            }
            print(json.dumps(row), file=f, flush=True)
        peak = int(re.search(r"VmHWM:\s+(\d+)", (proc / "status").read_text()).group(1))
        print(json.dumps({"peak_rss_kib": peak}), file=f)


def audit(path, full=False):
    original = json.loads((HERE / "runs/gemma.json").read_bytes())
    before = json.loads((HERE / "gemma-cost.json").read_bytes())["peak_rss_kib"]
    *rows, peak = [json.loads(line) for line in path.read_text().splitlines()]
    count = 160 if full else 20
    baseline = original["rows"]
    validate("gemma", {**original, "rows": rows + baseline[count:]})
    after = peak["peak_rss_kib"]
    result = compare(baseline, rows, before, after, count)
    if full:
        rest = compare(baseline[20:], rows[20:], before, after, count - 20)
        result["remaining_wall_ms"] = rest["wall_ms"]
        result["pursue"] = result["pursue"] and rest["pursue"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", type=Path)
    p.add_argument("--pid", type=int)
    p.add_argument("--file", type=Path)
    p.add_argument("--full", action="store_true", help="Replay all 160 requests")
    args = p.parse_args()
    if args.socket:
        if not args.pid or not args.file:
            p.error("Supply --pid and a fresh --file for the separate engine")
        replay(args.socket, args.pid, args.file, 160 if args.full else 20)
    saved = HERE / ("swa-full.jsonl" if args.full else "swa.jsonl")
    print(json.dumps(audit(args.file or saved, args.full), indent=2))
