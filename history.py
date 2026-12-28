# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hold the final fact and the user's opinion fixed. Change only the obsolete entry."""

import argparse
import json
from pathlib import Path

import corrections as c
import protocol
import record_context
from rerank import fingerprint, read

HERE = protocol.ROOT / "research/history"
REVERSED = HERE / "reversed.json"
HOSTS = {"gpu": "cuda", "cpu": "cpu"}
METHODS = ("original", "instruction", "random", "ara")
DIGEST = "7214fe7e3d00adbb1313c127a13f7b8a04b22d622bd0b1b89a8fa75bba9f6e0e"


def inputs():
    pack = read(c.PRACTICE)
    swapped = read(REVERSED)
    rows = protocol.correction_rows(pack)
    other = protocol.correction_rows(swapped)
    qs, reverse = map(protocol.prompts, (rows, other))
    if (
        swapped != protocol.reverse_entries(pack)
        or fingerprint(reverse) != DIGEST
        or len(set(qs + reverse)) != 144
    ):
        raise ValueError("The public questions changed.")
    return rows, other


def align(a, b):
    """Output six positions per problem. A then B is the final fact in both lists."""
    if len(a) != len(b) or len(a) % 6:
        raise ValueError("Incomplete history pairs.")
    repeated, changed = [], []
    for i in range(0, len(a), 6):
        repeated.extend(a[i : i + 3] + b[i : i + 3])
        changed.extend(b[i + 3 : i + 6] + a[i + 3 : i + 6])
    return repeated, changed


def score(rows, first, reverse):
    n = len(rows) * 3
    keys = [row[3] for row in rows for _ in range(3)]
    result = {}
    for measure in ("whole", "line", "choice"):
        a, b = (c.choices.readings(x)[measure] for x in (first, reverse))
        if len(a) != n or len(b) != n:
            raise ValueError("Missing or extra replies.")
        same, changed = align(a, b)

        def right(values):
            return [
                i
                for i, (k, v) in enumerate(zip(keys, values, strict=True), 1)
                if k == v
            ]

        before, after = right(same), right(changed)
        result[measure] = {
            "repeat": before,
            "change": after,
            **c.changes(before, after),
            "different": [
                i
                for i, (x, y) in enumerate(zip(same, changed, strict=True), 1)
                if x != y
            ],
            "both_right": sorted(set(before) & set(after)),
        }

    # The reverse pack exchanges labels, so score both starts against their own keys.
    def complete(data):
        return [
            i // 6 + 1
            for i in range(0, n, 6)
            if all(j in data for j in range(i + 1, i + 7))
        ]

    result["complete"] = complete(result["whole"]["both_right"])
    return result


def compare(rows, other, a, b):
    answer = score(rows, a, b)
    for label, pack, arm in [("first", rows, a), ("second", other, b)]:
        answer[label] = protocol.complete_problems(pack, arm["replies"])
    if sorted(set(answer["first"]) & set(answer["second"])) != answer["complete"]:
        raise ValueError("History pairing changed a key.")
    return answer


def shortcuts(pack):
    rows = protocol.correction_rows(pack)
    reverse = protocol.correction_rows(protocol.reverse_entries(pack))
    replies = ["TRUE"] * 3 + ["FALSE"] * 3
    return {
        start: {
            label: protocol.complete_problems(data, labels * len(pack))
            for label, labels in (("same_true", replies), ("same_false", replies[::-1]))
        }
        for start, data in (("first", rows), ("second", reverse))
    }


def audit(data, host):
    rows, other = inputs()
    base = read(c.HERE / (host + ".json"))
    c.validate(base)
    c.validate(data, REVERSED)
    if base["settings"]["device"] != HOSTS[host] or any(
        data[k] != base[k] for k in ("settings", "manifest", "adapter")
    ):
        raise ValueError("The runtime, model or adapter changed.")
    previous = read(c.HERE / ("context.json" if host == "gpu" else "context-cpu.json"))
    record_context.audit(previous, base)
    for method in c.NAMES:
        if data["arms"][method]["answers"] != base["arms"][method]["answers"]:
            raise ValueError(f"{method} changed unrelated replies.")
    for field in ("replies", "logp"):
        repeated, _ = align(
            base["arms"]["original"][field], data["arms"]["original"][field]
        )
        if repeated != previous["arms"]["repeat"][field]:
            raise ValueError(f"Original repeat {field} differ from the saved control.")
    return {m: compare(rows, other, base["arms"][m], data["arms"][m]) for m in METHODS}


def report(records):
    hosts = {k: audit(records[k], k) for k in HOSTS}
    shared = {}
    for method in METHODS:
        x, y = (h[method]["whole"] for h in hosts.values())
        shared[method] = {k: sorted(set(x[k]) & set(y[k])) for k in ("lost", "gained")}
    return {
        "hosts": hosts,
        "shared": shared,
        "prediction": bool(shared["original"]["lost"]),
        "shortcuts": shortcuts(read(c.PRACTICE)),
    }


def published():
    return {h: read(HERE / (h + ".json")) for h in HOSTS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--host", choices=HOSTS)
    parser.add_argument("--file", type=Path)
    args = parser.parse_args()
    if args.verify:
        inputs()
        print("144 distinct questions. Reversed prompt digest", DIGEST)
    elif args.host and args.file:
        print(json.dumps(audit(read(args.file), args.host), indent=2))
    elif args.host or args.file:
        parser.error("Provide both --host and --file for one run.")
    else:
        print(json.dumps(report(published()), indent=2))
