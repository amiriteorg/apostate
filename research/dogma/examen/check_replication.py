# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regrade the new transactions separately, without pooling them with the first 20."""

import argparse
import json
from pathlib import Path

import audit_exam
import balance
import check_exam
import collect_exam as job
import examen as ex
import replicate
from examen import check

DATA = "replication.jsonl"
REPORT = "replication-scores.json"


def count(rows):
    direct = [ex.digit(q["direct"]) for q in rows]
    whole = [balance.valid(q["whole"]) for q in rows]
    before = [q["direct_right"] for q in rows]
    after = [q["units_right"] for q in rows]
    n78 = sum(bool(x and x[-1] in "78") for x in whole)
    return {
        "seed": replicate.SEED,
        "valid_direct": len(rows) - direct.count(None),
        "valid_whole": len(rows) - whole.count(None),
        "baseline": sum(before),
        "units": sum(after),
        "exact": sum(q["exact"] for q in rows),
        "gains": sum(b and not a for a, b in zip(before, after, strict=True)),
        "losses": sum(a and not b for a, b in zip(before, after, strict=True)),
        "direct_pairs": sum(all(before[i : i + 2]) for i in range(0, len(rows), 2)),
        "whole_pairs": sum(all(after[i : i + 2]) for i in range(0, len(rows), 2)),
        "direct78": sum(x in ("7", "8") for x in direct),
        "end78": n78,
        "prediction": sum(after) - sum(before) >= 4 and n78 < 15,
    }


def build(batches, pieces):
    ref, groups = replicate.fixed()
    check(set(batches) == set(groups), "Expected both replication batches")
    check(
        all(pieces[str(t)] == d for t, d in zip(ref["digits"], ex.DIGITS, strict=True)),
        "Wrong digit IDs",
    )
    receipts = {}
    for m, (qs, ids) in groups.items():
        job.verify(batches[m], qs, ids)
        for r in batches[m]:
            check_exam.validate(r, ref, pieces)
        receipts[m] = job.ticket(m, "balance", batches[m])["sha"]
    full, single = replicate.MODES
    rows = []
    for q, t, d, w in zip(
        groups[single][0], groups[full][0], batches[single], batches[full], strict=True
    ):
        check(
            all(d[k] == w[k] for k in ("tokens", "slot", "width", "id")),
            "Changed batch position",
        )
        key, solution = audit_exam.solve(q["prompt"])
        check(key == q["expected"] == t["expected"][-1], "Wrong answer key")
        value = balance.valid(w)
        rows.append(
            {
                **q,
                "solution": solution,
                "whole_prompt": t["prompt"],
                "whole_sha": t["prompt_sha"],
                "amount": t["expected"],
                "whole": w,
                "direct": d,
                "direct_right": ex.digit(d) == key,
                "exact": value == t["expected"],
                "units_right": bool(value and value[-1] == key),
            }
        )
    report = {**count(rows), "pieces": pieces, "receipts": receipts}
    return {DATA: ex.encode(rows), REPORT: ex.encode([report])}, report


def verify():
    rows = ex.lines(ex.read(DATA))
    pieces = json.loads(ex.read(REPORT))["pieces"]
    batches = {
        m: [q[k] for q in rows]
        for m, k in zip(replicate.MODES, ("whole", "direct"), strict=True)
    }
    files, result = build(batches, pieces)
    for name, value in files.items():
        check(ex.read(name) == value, "Changed replication in " + name)
    return result


def collect(folder, out, tokenizer):
    ref, groups = replicate.fixed()
    batches = {
        m: job.saved(folder, m, "balance", qs, ids) for m, (qs, ids) in groups.items()
    }
    files, result = build(
        batches, check_exam.token_map(ref, batches.values(), tokenizer)
    )
    check_exam.save(files, out)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", nargs=2, type=Path, metavar=("BATCHES", "OUT"))
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            collect(*args.collect, args.tokenizer) if args.collect else verify(),
            indent=2,
        )
    )
