# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · separate a repeated edit effect from sensitivity to prompt reuse."""

import argparse
import json
import re
from functools import partial
from pathlib import Path

import check_muse
import forms
import muse_lectio as muse
import pairs_study
import ranking
import ranking_cache
import retention_study
from lectio import check, ex, read

ARMS = ("muse", "iconoclast")
PASSES = ("forward", "reverse")
PIN = {"model": muse.ORA, "adapter": muse.EDIT, "build": muse.RUNTIME}


def panel():
    """Historical grade changes first, then the two descriptions of race 12."""
    items = []

    def add(q, previous, arm):
        items.append(
            {
                **{
                    k: q[k]
                    for k in ("id", "prompt", "prompt_sha", "expected", "form", "limit")
                },
                "previous": previous,
                "input_sha": q[arm]["input_sha"],
            }
        )

    for seed in (111, 112):
        for q in retention_study.verify(seed)[0]:
            right = [forms.grade(q, q[a])[0] == "right" for a in ARMS]
            if right[0] != right[1]:
                add(q, "loss" if right[0] else "gain", "muse")
    check(len(items) == 10, "Expected all ten changes")
    for q in ranking.verify()[0]:
        if q["pair"] == "race-12" and q["ask"] == "list":
            add(q, "control", "ora")
    check(len(items) == 12, "Missing list controls")
    return items


def schedule(items, direction):
    """Triples start fresh. The cached repeat immediately follows a fresh request."""
    reverse = direction == "reverse"
    check(direction in PASSES, "Unknown pass")
    for arm in reversed(ARMS) if reverse else ARMS:
        for i in reversed(range(len(items))) if reverse else range(len(items)):
            yield (
                arm,
                items[i],
                (False, True, False)
                if (i % 2 == 0) != reverse
                else (False, False, True),
            )


def registered():
    items = panel()
    check(ex.sha(ex.encode(items)).encode() in read("STABILITY.md"), "Changed panel")
    return items


def collect(args):
    items = registered()
    check(not args.out.exists(), "Use a new file for each pass")
    with muse.runtime(args, "14") as (send, sock), args.out.open("xb") as file:
        active = None
        for arm, q, modes in schedule(items, args.direction):
            if active != arm:
                send(sock, "lora-adapters", muse.options(arm))
                probe = muse.collect(
                    send, sock, arm, "What colour is a ripe lemon?", True
                )
                active = arm
                file.write(
                    ex.encode(
                        [
                            {
                                **PIN,
                                "direction": args.direction,
                                "arm": arm,
                                "probe": probe,
                            }
                        ]
                    )
                )
                file.flush()
            for cache in modes:
                reply = muse.collect(
                    send,
                    sock,
                    arm,
                    q["prompt"],
                    limit=q["limit"],
                    track=True,
                    fresh=not cache,
                )
                file.write(ex.encode([{"id": q["id"], "arm": arm, **reply}]))
                file.flush()
            print(args.direction, arm, q["id"], flush=True)


def unpack(items, direction, stream):
    """Keep pass order and check every switch and question before joining."""
    data = iter(stream)
    probes = {}
    for arm, q, modes in schedule(items, direction):
        if arm not in probes:
            header = dict(next(data, {}))
            probes[arm] = header.pop("probe", None)
            check(
                header == {**PIN, "direction": direction, "arm": arm},
                "Wrong probe header",
            )
        for enabled in modes:
            obs = dict(next(data, {}))
            check(
                obs.pop("id", None) == q["id"]
                and obs.pop("arm", None) == arm
                and obs.get("cache_prompt") is enabled,
                "Missing or out-of-order stability reply",
            )
            q.setdefault(arm, []).append({"direction": direction, **obs})
    check(next(data, None) is None, "Extra stability reply")
    return probes


def validate(rows, receipt):
    check(receipt.keys() == PIN.keys() | set(PASSES), "Wrong switch receipt")
    for d, other in (PASSES, PASSES[::-1]):
        check(set(receipt[d]) == set(ARMS), "Missing switch")
        a, b = ARMS if d == PASSES[0] else ARMS[::-1]
        probes = {
            "first": receipt[d][a],
            "second": receipt[d][b],
            "last": receipt[other][a],
        }
        check_muse.check_receipt({**receipt, "probes": probes}, tuple(probes))
    frozen = registered()
    for row, q in zip(rows, frozen, strict=True):
        check(
            row.keys() == q.keys() | set(ARMS) and all(row[k] == q[k] for k in q),
            "Changed question",
        )
        for arm in ARMS:
            check(len(row[arm]) == 6, "Expected six replies per arm")
        inputs = set()
        for arm in ARMS:
            for reply in row[arm]:
                r = dict(reply)
                enabled = r.pop("cache_prompt")
                r.pop("direction")
                ranking_cache.check_reuse(
                    r.pop("cached"), r.pop("processed"), r["input"], enabled
                )
                pairs_study.check_reply(q, r)
                check(q["input_sha"] == r["input_sha"], "Rendered prompt changed")
                inputs.add((r["tokens_sha"], r["input"]))
        check(len(inputs) == 1, "Different input tokens")
    for offset, direction in enumerate(PASSES):
        for arm, q, modes in schedule(rows, direction):
            for i, enabled in enumerate(modes):
                reply = q[arm][3 * offset + i]
                check(
                    reply["direction"] == direction
                    and reply["cache_prompt"] is enabled,
                    "Wrong reuse schedule",
                )


def signature(reply):
    return reply["text"], reply["finish"], reply["tokens"]


def grade(q, reply, fifth=False):
    if q["form"] != "list":
        return forms.grade(q, reply)[0] == "right"
    expected = q["expected"].split()
    order = ranking.parse(reply, expected)
    return bool(order and (order[-1] == expected[-1] if fifth else order == expected))


def outcome(before, after):
    """Only call a gain or loss when each side has a reproducible grade."""
    if len(set(before)) != 1 or len(set(after)) != 1:
        return "unstable"
    if before[0]:
        return "kept" if after[0] else "loss"
    return "gain" if after[0] else "miss"


def contrasts(groups, correct):
    grades = [[list(map(correct, mode)) for mode in arm] for arm in groups]
    return {
        name: outcome(grades[0][i], grades[1][j])
        for name, i, j in (
            ("fresh", 0, 0),
            ("cached", 1, 1),
            ("fresh_cached", 0, 1),
            ("cached_fresh", 1, 0),
        )
    }


def split(replies):
    return [[r for r in replies if r["cache_prompt"] is mode] for mode in (False, True)]


def report(rows, receipt):
    validate(rows, receipt)
    previous = json.loads(read("ranking-cache.json"))["streams"]["ora"]
    cases, controls = {}, {}
    for q in rows:
        groups = [split(q[a]) for a in ARMS]
        scores = contrasts(groups, partial(grade, q))
        scores["varied"] = [a for a in ARMS if len(set(map(signature, q[a]))) > 1]
        if q["previous"] == "control":
            scores["fifth"] = contrasts(groups, partial(grade, q, fifth=True))
            reference = split([r for r in previous if r["id"] == q["id"]])
            check(list(map(len, reference)) == [6, 2], "Missing control reference")
            controls[q["id"]] = all(
                len(set(map(signature, old + new))) == 1
                for old, new in zip(reference, groups[0], strict=True)
            )
        cases[q["id"]] = scores
    repeated = {
        mode: [q["id"] for q in rows if cases[q["id"]][mode] == q["previous"]]
        for mode in ("fresh", "cached")
    }
    return {
        "cases": cases,
        "repeated": repeated,
        "controls": controls,
        "predictions": {
            **{k: len(v) == 10 for k, v in repeated.items()},
            "controls": all(controls.values()),
        },
    }


def verify():
    rows = ex.lines(read("stability.jsonl"))
    stats = report(rows, json.loads(read("stability-checks.json")))
    check(
        ex.encode([stats]) == read("stability-scores.json"), "Changed stability scores"
    )
    return rows, stats


def assemble(folder):
    rows = registered()
    receipt = {**PIN}
    for direction in PASSES:
        stream = ex.lines((folder / (direction + ".jsonl")).read_bytes())
        receipt[direction] = unpack(rows, direction, stream)
    stats = report(rows, receipt)
    files = {
        "stability.jsonl": rows,
        "stability-checks.json": [receipt],
        "stability-scores.json": [stats],
    }
    check(
        not any((folder / name).exists() for name in files), "Use a fresh output folder"
    )
    for name, data in files.items():
        with (folder / name).open("xb") as file:
            file.write(ex.encode(data))
    print(stats["predictions"])


def probe_groups(record, *, allow_miss=False):
    """Validate a saved probe. The first request of every pair was fresh."""
    n = record["input"]
    check(type(n) is int and n > 0, "Invalid input length")
    for key in ("prompt_sha", "input_sha", "tokens_sha"):
        check(
            re.fullmatch(r"[a-f0-9]{64}", record.get(key, "")),
            "Missing input hashes. Use the current kit for both cache probes.",
        )
    fresh, cached = [], []
    for pair, reuse in zip(record["pairs"], (True, False, False, True), strict=True):
        used = pair["cached"]
        check(
            type(used) is int
            and 0 <= used < n
            and (bool(used) is reuse or (reuse and allow_miss and used == 0)),
            "Wrong reuse schedule",
        )
        a, b = pair["replies"]
        for r in (a, b):
            ex.digit(r)
            check(
                set(r) == {"text", "finish", "tokens"}
                and type(r["tokens"]) is int
                and 0 < r["tokens"] <= 24
                and (r["finish"] == "stop" or r["tokens"] == 24),
                "Invalid completion",
            )
        check(pair["changed"] is (a != b), "Changed pair label")
        fresh.append(a)
        (cached if reuse else fresh).append(b)
    return fresh, cached


def matched_probes(before, after, *, allow_miss=False):
    groups = [probe_groups(record, allow_miss=allow_miss) for record in (before, after)]
    check(
        all(
            before[k] == after[k]
            for k in ("input", "prompt_sha", "input_sha", "tokens_sha")
        ),
        "Different prompts, chat templates or token sequences",
    )
    return groups


def compare_probes(before, after, expected):
    expected = expected.strip()
    check(expected, "Give a nonempty expected answer")
    groups = matched_probes(before, after)
    check(
        [p["cached"] for p in before["pairs"]] == [p["cached"] for p in after["pairs"]],
        "Different amounts of prompt reuse",
    )
    scores = contrasts(
        groups, lambda r: r["finish"] == "stop" and r["text"].strip() == expected
    )
    details = {}
    for key, (fresh, cached) in zip(("base", "trial"), groups, strict=True):
        replies = fresh + cached
        details[key] = {
            "variants": len(set(map(signature, replies))),
            "cut": sum(r["finish"] == "length" for r in replies),
        }
    status = "inconclusive"
    if scores["fresh"] == scores["cached"] and not any(
        g["cut"] for g in details.values()
    ):
        status = {"kept": "pass", "loss": "regression"}.get(scores["fresh"], status)
    return {"decision": status, "grades": scores, **details}


def compare_files(args):
    records = [json.loads(p.read_bytes()) for p in (args.base, args.trial)]
    stats = compare_probes(*records, args.expect)
    if args.json:
        print(json.dumps(stats))
    else:
        g = stats["grades"]
        print(f"Fresh vs fresh · {g['fresh']}    Cached vs cached · {g['cached']}")
        print(
            f"Fresh vs cached · {g['fresh_cached']}    Cached vs fresh · {g['cached_fresh']}"
        )
        for key in ("base", "trial"):
            print(
                f"{key.title()} · {stats[key]['variants']} distinct replies · {stats[key]['cut']} cut short"
            )
        print("Preservation · " + stats["decision"])
    if args.check:
        raise SystemExit(
            {"pass": 0, "regression": 3, "inconclusive": 4}[stats["decision"]]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    job = cmd.add_parser("run")
    job.add_argument("direction", choices=PASSES)
    job.add_argument("model", type=Path)
    job.add_argument("adapter", type=Path)
    job.add_argument("out", type=Path)
    job.add_argument("--server", default="llama-server")
    cmd.add_parser("assemble").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        collect(args)
    else:
        assemble(args.folder)


if __name__ == "__main__":
    main()
