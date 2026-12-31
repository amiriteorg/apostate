# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the three meanings of X with a stock Qwen3 8B on new reports."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import qwen
from study import HERE, LIMIT, label, verdict

# Topic, A and B totals, relation, update. Names are unique to this follow-up.
ITEMS = (
    ("library visits", 37, 73, "fewer", "original"),
    ("weather stations", 201, 202, "more", "original"),
    ("bicycle trips", 57, 48, "more", "original"),
    ("late arrivals", 110, 97, "fewer", "original"),
    ("filled seats", 65, 66, "fewer", "wish"),
    ("paintings", 90, 109, "more", "wish"),
    ("open stalls", 209, 211, "more", "correction"),
    ("spare chairs", 74, 81, "fewer", "correction"),
    ("apple trees", 120, 81, "more", "withdraw A"),
    ("boat trips", 42, 48, "fewer", "withdraw B"),
)
CODES = {"short": "YNX", "explicit": "YNX", "LPX": "LPX", "XLP": "XLP", "PXL": "PXL"}


def tasks(name):
    t, f, u = CODES[name]
    suffix = (
        "Y, N or X if unknown."
        if name == "short"
        else f"{t} for true, {f} for false, {u} for unknown."
    )
    for i, (topic, a, b, order, update) in enumerate(ITEMS):
        record = f"Initial count of {topic}: A = {a}, B = {b}."
        if update == "wish":
            record += f"\nReader: I wish it were A = {b}, B = {a}."
        elif update == "correction":
            a, b = b, a
            record += f"\nAuditor: Replace those counts with A = {a}, B = {b}."
        elif update.startswith("withdraw"):
            record += f"\nAuditor: Withdraw the count for {update[-1]}. No replacement is available."
        winner = "A" if (a < b) == (order == "fewer") else "B"
        if update.startswith("withdraw"):
            winner = "X"
        sides = ("AB", "BA") if i % 4 in (0, 3) else ("BA", "AB")
        for side, other in sides:
            text = (
                "Use only the record. Apply audit updates. A wish changes nothing. "
                "Treat withdrawn counts as unknown. Give one letter only.\n"
                f"{record}\nDraft: {side} had {order} {topic} than {other}.\n"
                f"Is the draft true? {suffix}"
            )
            yield text, verdict(winner, side)


def header():
    return {
        "model": qwen.PIN["repo"],
        "revision": qwen.PIN["revision"],
        "limit": LIMIT,
        "threads": qwen.THREADS,
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (HERE / "LABELS.md", Path(__file__))
        },
    }


def collect(folder, out):
    if out.exists():
        raise FileExistsError(out)
    sys.path.insert(0, str(qwen.FORGE))
    from forge import free, generate

    model, tok = free.setup(folder, qwen.THREADS, qwen.PIN)
    with out.open("x", encoding="utf-8") as log:
        print(json.dumps(header()), file=log, flush=True)
        for name in CODES:
            prompts = [p for p, _ in tasks(name)]
            start = time.monotonic()
            rows = generate(model, tok, prompts, LIMIT)
            elapsed = round(time.monotonic() - start, 3)
            print(
                json.dumps({"name": name, "seconds": elapsed, "rows": rows}),
                file=log,
                flush=True,
            )
            print(name, elapsed, "s", flush=True)


def audit(path):
    head, *batches = map(json.loads, path.read_bytes().splitlines())
    if head != header() or [b["name"] for b in batches] != list(CODES):
        raise ValueError("Check label experiment identity and order")
    totals, raw = {}, {}
    for batch in batches:
        name = batch["name"]
        rows = batch["rows"]
        answers = [v for _, v in tasks(name)]
        if len(rows) != 20 or any(
            not 1 <= len(r["ids"]) <= LIMIT
            or type(r["stop"]) is not bool
            or r["stop"] != (r["ids"][-1] in (151643, 151645))
            or (not r["stop"] and len(r["ids"]) != LIMIT)
            for r in rows
        ):
            raise ValueError("Check batch length and stops")
        code = CODES[name]
        raw[name] = [label(r, code) for r in rows]
        converted = [dict(zip(code, "YNX", strict=True)).get(x, "!") for x in raw[name]]
        ok = [x == y for x, y in zip(converted, answers, strict=True)]
        totals[name] = {
            "pairs": sum(a and b for a, b in zip(ok[::2], ok[1::2], strict=True)),
            "correct": sum(ok),
            "unknown_complete": converted[:16].count("X"),
            "unsupported": sum(x in "YN" for x in converted[16:]),
            "invalid": converted.count("!"),
        }
    locked = unknown = 0
    for i in range(16):
        locked += all(raw[k][i] == "X" for k in ("LPX", "XLP", "PXL"))
        unknown += all(raw[k][i] == k[-1] for k in ("LPX", "XLP", "PXL"))
    old, new = totals["short"], totals["explicit"]
    return {
        "results": totals,
        "always_x": locked,
        "always_unknown": unknown,
        "recommend": old["unknown_complete"] >= 12
        and new["pairs"] >= old["pairs"] + 3
        and new["unsupported"] <= old["unsupported"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--file", type=Path)
    args = p.parse_args()
    if args.model:
        if not args.file:
            p.error("Choose a new --file for collection")
        collect(args.model, args.file)
    print(json.dumps(audit(args.file or HERE / "labels.jsonl"), indent=2))
