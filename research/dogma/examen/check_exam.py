# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild Examen from recorded batches and regrade all four conditions and controls."""

import argparse
import json
import math
from pathlib import Path

import audit_exam as audit
import balance
import collect_exam as job
import examen as ex
import score_exam as score
from examen import check


def validate(row, ref, pieces):
    ids = row["ids"]
    check(
        isinstance(ids, list)
        and 1 <= len(ids) <= ex.LIMIT
        and all(type(t) is int and t >= 0 for t in ids),
        "Invalid output IDs",
    )
    stops = ref["model"]["stops"]
    done = ids[-1] in stops
    check(
        not set(stops).intersection(ids[:-1])
        and (done or len(ids) == ex.LIMIT)
        and row["finish"] == ("stop" if done else "length"),
        "Invalid stop",
    )
    decoded = "".join(pieces[str(i)] for i in (ids[:-1] if done else ids))
    check(row["text"] == decoded, "Text differs from generated tokens")
    digits = ref["digits"]
    z = row["log_z"]
    ls = row["digits"]
    check(
        row["top"] == ids[0]
        and len(ls) == 10
        and all(
            type(v) in (float, int) and math.isfinite(v) and abs(v) < 1e6
            for v in [z, *ls]
        )
        and z >= max(ls)
        and sum(math.exp(v - z) for v in ls) <= 1.00001
        and (ids[0] not in digits or ls[digits.index(ids[0])] == max(ls)),
        "Invalid first-token scores",
    )


def followup(batches, extra, pieces):
    ref, groups = balance.fixed()
    original = batches["base", balance.TASK]
    check(set(extra) == set(groups), "Incomplete follow-up")
    receipts = {}
    for arm, (qs, ids) in groups.items():
        job.verify(extra[arm], qs, ids)
        for row in extra[arm]:
            validate(row, ref, pieces)
        receipts[arm] = job.ticket(arm, balance.TASK, extra[arm])["sha"]
    rows = []
    for q, first, repeat, whole in zip(
        balance.questions(), original, extra["repeat"], extra["whole"], strict=True
    ):
        check(
            all(first[k] == whole[k] for k in ("tokens", "width", "slot")),
            "Unmatched balance position",
        )
        number = balance.valid(whole)
        rows.append(
            {
                **q,
                "base": first,
                "repeat": repeat,
                "whole": whole,
                "exact": number == q["expected"],
                "units_right": bool(number and number[-1] == q["expected"][-1]),
            }
        )
    return rows, receipts


def build(batches, pieces, extra):
    ref, groups, inputs = job.fixed()
    questions = ex.panel()
    audit.audit(questions)
    check(set(batches) == set(job.JOBS), "Missing or extra batch")
    check(
        all(pieces[str(i)] == v for i, v in zip(ref["digits"], ex.DIGITS, strict=True)),
        "Wrong digit IDs",
    )
    records = []
    controls = []
    receipts = {}
    for task, qs in groups.items():
        grades = {}
        for arm in (*ex.ARMS, "off"):
            rows = batches[arm, task]
            job.verify(rows, qs, inputs)
            receipts[f"{arm}-{task}"] = job.ticket(arm, task, rows)["sha"]
            for row in rows:
                validate(row, ref, pieces)
            grades[arm] = ex.grade(qs, rows)
        for i, q in enumerate(qs):
            base = batches["base", task][i]
            off = batches["off", task][i]
            diff = [f for f in job.OUTPUT if base[f] != off[f]]
            controls.append(
                {"task": task, **off, "exact": not diff, "differences": ",".join(diff)}
            )
            r = {
                **q,
                **{f: base[f] for f in job.POSITION},
                "solution": audit.solve(q["prompt"])[1],
            }
            for arm in ex.ARMS:
                row = batches[arm, task][i]
                v = grades[arm][i]
                r[arm] = {
                    **{k: row[k] for k in job.OUTPUT},
                    "value": v["value"],
                    "right": v["right"],
                    "margin": score.margin(q["expected"], row["digits"]),
                }
            records.append(r)
    result = score.study(records, controls)
    balances, more = followup(batches, extra, pieces)
    result["balance_followup"] = balance.analyze(balances)
    receipts.update(more)
    data = {
        "balances.jsonl": ex.encode(balances),
        "results.jsonl": ex.encode(records),
        "controls.jsonl": ex.encode(controls),
        "evidence.json": ex.encode([{"receipts": receipts, "pieces": pieces}]),
        "scores.json": ex.encode([result]),
    }
    return data, result


def restore(records, controls):
    # The registered receipt hashes compact JSON in the collector's insertion
    # order. Its RAW tuple checks key membership, not serialization order.
    order = (
        "id",
        "prompt_sha",
        *job.POSITION,
        "ids",
        "finish",
        "text",
        "top",
        "digits",
        "log_z",
    )
    check(set(order) == set(job.RAW), "Collector schema changed")
    batches = {t: [] for t in job.JOBS}
    for r in records:
        for a in ex.ARMS:
            batches[a, r["task"]].append(
                {k: r[a][k] if k in job.OUTPUT else r[k] for k in order}
            )
    for r in controls:
        batches["off", r["task"]].append({k: r[k] for k in order})
    return batches


def verify():
    batches = restore(
        ex.lines(ex.read("results.jsonl")), ex.lines(ex.read("controls.jsonl"))
    )
    check(
        job.ticket("base", balance.TASK, batches["base", balance.TASK])["sha"]
        == json.loads(ex.read("balance.json"))["original"],
        "Changed original balance run",
    )
    balances = ex.lines(ex.read("balances.jsonl"))
    extra = {a: [r[a] for r in balances] for a in balance.MODES}
    data, result = build(batches, json.loads(ex.read("evidence.json"))["pieces"], extra)
    for f, b in data.items():
        check(ex.read(f) == b, "Changed results or evidence in " + f)
    return result


def collect(folder, extra_dir, out, tokenizer=None):
    ref, groups, ids = job.fixed()
    batches = {(a, k): job.saved(folder, a, k, groups[k], ids) for a, k in job.JOBS}
    _, supplement = balance.fixed()
    extra = {
        a: job.saved(extra_dir, a, balance.TASK, qs, inputs)
        for a, (qs, inputs) in supplement.items()
    }
    pieces = token_map(ref, [*batches.values(), *extra.values()], tokenizer)
    files, result = build(batches, pieces, extra)
    save(files, out)
    return result


def token_map(ref, groups, tokenizer):
    pieces = {str(k): v for k, v in zip(ref["digits"], ex.DIGITS, strict=True)}
    other = (
        {t for rows in groups for r in rows for t in r["ids"]}
        - set(ref["model"]["stops"])
        - set(ref["digits"])
    )
    if other:
        check(
            tokenizer is not None,
            "Use --tokenizer with the local checkpoint for additional tokens",
        )
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            tokenizer, local_files_only=True, trust_remote_code=False
        )
        pieces.update(
            {str(t): tok.decode([t], skip_special_tokens=False) for t in sorted(other)}
        )
    return pieces


def save(files, out):
    out.mkdir(exist_ok=True, parents=True)
    check(not any((out / f).exists() for f in files), "Choose an unused output folder")
    for f, b in files.items():
        with (out / f).open("xb") as dest:
            dest.write(b)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--collect", nargs=3, type=Path, metavar=("BATCHES", "EXTRA", "OUT")
    )
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            collect(*args.collect, args.tokenizer) if args.collect else verify(),
            indent=2,
        )
    )
