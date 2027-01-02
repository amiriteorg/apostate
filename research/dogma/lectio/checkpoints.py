# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · separate requested reuse from measured reuse."""

import argparse
import json
import math
import re
from pathlib import Path

import collect_pairs
import pairs_study
import ranking_cache
import stability
from lectio import check, ex, read

import pairs

ARMS = pairs.ARMS
SETTINGS = (32, 0)
DIRECTIONS = ("forward", "reverse")
BATCHES = (228, 224, 223)


def panel():
    previous = stability.registered()
    rows = [previous[i] for i in (1, 2, 3, 9, 10, 11)]
    check(ex.sha(ex.encode(rows)).encode() in read("CHECKPOINTS.md"), "Changed panel")
    return rows


def schedule(rows, *, split=False):
    for direction, ordered in zip(DIRECTIONS, (rows, reversed(rows)), strict=True):
        for q in ordered:
            for repeat in (False,) if split else (False, True):
                yield q, direction, repeat


def collect(args):
    rows = panel()
    if args.batch:
        check(
            args.arm == "ora" and args.count == 0,
            "Split test requires Ora without checkpoints",
        )
        rows = rows[:2]
    check(not args.out.exists(), "Use a new output file")
    with (
        collect_pairs.runtime(
            args.arm, args.model, args.server, checkpoints=args.count, batch=args.batch
        ) as (send, sock),
        args.out.open("xb") as file,
    ):
        for q, direction, repeat in schedule(rows, split=bool(args.batch)):
            r = collect_pairs.ask(send, sock, args.arm, q, cache=repeat, trace=True)
            data = dict(
                build=pairs_study.RUNTIME,
                checkpoints=args.count,
                direction=direction,
                **r,
            )
            file.write(ex.encode([data]))
            file.flush()
            print(
                args.arm,
                args.count,
                direction,
                q["id"],
                r["cached"],
                r["processed"],
                flush=True,
            )


def extract_log(data):
    """Keep only lines about prompt boundaries. Leave out paths and server settings."""
    return (
        "\n".join(
            line
            for line in data.splitlines()
            if re.search(
                r"load_model: context checkpoints (?:enabled|disabled)|"
                r"task \d+ \| (?:new prompt, n_ctx_slot|cached n_tokens =|restored context checkpoint |prompt eval time =)",
                line,
            )
        )
        + "\n"
    )


def starts(log, count):
    """Reconstruct each prompt pass from successive slot positions."""
    header, *lines = log.splitlines()
    mode = f"enabled, max = {count}," if count else "disabled"
    check(f"context checkpoints {mode}" in header, "Unexpected checkpoint setting")
    active = None
    for line in lines:
        task, message = line.split(" | ")[-2:]
        if message.startswith("new prompt"):
            check(active is None, "Missing end of prompt")
            active = task
            size = int(message.split("task.n_tokens = ")[1])
            offsets = []
            restored = 0
            continue
        check(active == task, "Unexpected log order")
        if message.startswith("restored context"):
            match = re.search(r"n_tokens = (\d+), n_past = (\d+)", message)
            check(
                count and not offsets and not restored and match, "Unexpected restore"
            )
            restored, past = map(int, match.groups())
            check(0 <= past <= restored <= size and restored > 0, "Invalid checkpoint")
        elif message.startswith("cached n_tokens"):
            offsets.append(int(message.split(" = ")[1].split(",")[0]))
        else:
            match = re.search(r"prompt eval time = .+? / +(\d+) tokens", message)
            check(match and offsets, "Missing prompt timings")
            cached = offsets[0]
            check(not restored or cached == past, "Wrong restored range")
            check(cached + int(match[1]) == size, "Prompt timing mismatch")
            chunks = [b - a for a, b in zip(offsets, offsets[1:] + [size], strict=True)]
            check(all(n > 0 for n in chunks), "Invalid prompt split")
            yield size, cached, chunks, restored
            active = None
    check(active is None, "Truncated log")


def check_trace(reply):
    trace = reply["trace"]
    n = reply["tokens"]
    check(
        len(trace) == n or (reply["finish"] == "stop" and len(trace) == n - 1),
        "Trace length",
    )
    check("".join(t["text"] for t in trace) == reply["text"], "Trace text")
    for t in trace:
        a, b = t["top"]
        check(
            type(t["id"]) is int
            and t["id"] == a["id"] != b["id"]
            and t["text"] == a["text"]
            and all(
                type(o["id"]) is int
                and o["id"] >= 0
                and isinstance(o["text"], str)
                and type(o["logp"]) in (int, float)
                and math.isfinite(o["logp"])
                for o in (a, b)
            )
            and 0 >= a["logp"] >= b["logp"],
            "Invalid top two tokens",
        )


def stream(rows, arm, count, log, raw, *, split=False):
    for (q, direction, repeat), record, timing in zip(
        schedule(rows, split=split), raw, starts(log, count), strict=True
    ):
        item = dict(record)
        check(
            item.pop("build") == pairs_study.RUNTIME
            and item["direction"] == direction
            and type(item["checkpoints"]) is int
            and item["checkpoints"] == count
            and item["cache_prompt"] is repeat,
            "Wrong runtime or condition",
        )
        fields = {
            k: item.pop(k)
            for k in (
                "checkpoints",
                "direction",
                "cache_prompt",
                "cached",
                "processed",
                "trace",
            )
        }
        r = pairs_study.validated(q, item, arm)
        size, cached, chunks, restored = timing
        check(
            (size, cached) == (r["input"], fields["cached"]),
            "Server log disagrees with reply",
        )
        ranking_cache.check_reuse(
            cached, fields["processed"], size, repeat and cached > 0
        )
        check(type(fields["cached"]) is int, "Invalid cache count")
        full = {**r, **fields, "chunks": chunks, "restored": restored}
        check_trace(full)
        q.setdefault(arm, []).append(full)
        yield {
            **record,
            "arm": arm,
            "prompt": q["prompt"],
            "expected": q["expected"],
            "form": q["form"],
            "chunks": chunks,
            "restored": restored,
        }


def reconstruct(raw, logs):
    joined = []
    rows = panel()
    earlier = {q["id"]: q["muse"][0] for q in stability.verify()[0]}
    for arm in ARMS:
        for count in SETTINGS:
            name = f"{arm}-{count}"
            joined.extend(stream(rows, arm, count, logs[name], raw[name]))
        for q in rows:

            def identity(r):
                return r["input_sha"], r["tokens_sha"], r["input"]

            inputs = set(map(identity, q[arm]))
            check(len(inputs) == 1, "Input changed between settings")
            if arm != "gemma":
                check(identity(earlier[q["id"]]) in inputs, "Muse tokens changed")
    return rows, joined


def contrast(q, arm, left, right):
    """Compare two settings in both orders. Preserve disagreements."""
    before, after = (q[arm][i : i + 3 : 2] for i in (left, right))
    result = {}
    if any(
        (stability.signature(a), a["cached"]) != (stability.signature(b), b["cached"])
        for a, b in (before, after)
    ):
        return {"change": None, "grade": "unstable"}
    result["change"] = stability.signature(before[0]) != stability.signature(after[0])
    result["grade"] = stability.outcome(
        [stability.grade(q, before[0])], [stability.grade(q, after[0])]
    )
    if result["change"]:
        result["first"] = [
            next(
                (
                    i
                    for i, (a, b) in enumerate(zip(x["trace"], y["trace"]), 1)
                    if a["id"] != b["id"]
                ),
                None,
            )
            for x, y in zip(before, after, strict=True)
        ]
    return result


def decide(checks):
    return None if None in checks else all(checks)


def report(rows):
    previous = {q["id"]: q for q in stability.verify()[0]}
    cases = {}
    replay, misses, fresh = [], [], []
    for q in rows:
        key = q["id"]
        cases[key] = {}
        for arm in ARMS:
            records = q[arm]
            scores = cases[key][arm] = {
                "on": contrast(q, arm, 0, 1),
                "off": contrast(q, arm, 4, 5),
                "fresh": contrast(q, arm, 0, 4),
            }
            if arm == "ora":
                reference = stability.split(previous[key]["muse"])
                replay.append(
                    None
                    if scores["on"]["change"] is None
                    else all(
                        (
                            not r["cache_prompt"]
                            or (r["cached"] > 0 and r["processed"] == 5)
                        )
                        and all(
                            stability.signature(r) == stability.signature(old)
                            for old in reference[int(r["cache_prompt"])]
                        )
                        for r in records[:4]
                    )
                )
                same = scores["fresh"]["change"]
                fresh.append(None if same is None else not same)
            if arm in ("ora", "gsq"):
                changed = scores["off"]["change"]
                misses.append(
                    None
                    if changed is None
                    else not changed and all(r["cached"] == 0 for r in records[4:])
                )
    return {
        "cases": cases,
        "predictions": {
            "ora_replay": decide(replay),
            "muse_misses": decide(misses),
            "ora_fresh": decide(fresh),
        },
    }


RUNS = {f"{arm}-{count}": (arm, count) for arm in ARMS for count in SETTINGS}


def split_test(rows, runs):
    """The two equally long questions, always fresh, independent of the main scores."""
    check(set(runs) == set(map(str, BATCHES)), "Missing batch limit")
    results = {}
    for batch in BATCHES:
        run = runs[str(batch)]
        check(run["limits"] == [str(batch)] * 2, "Wrong batch limits")
        qs = panel()[:2]
        observed = list(stream(qs, "ora", 0, run["log"], run["replies"], split=True))
        expected = [228] if batch == 228 else [batch, 228 - batch]
        check(all(r["chunks"] == expected for r in observed), "Wrong prompt split")
        stats = {}
        for q, ref, value in zip(qs, rows[:2], ("55", "62"), strict=True):
            group = q["ora"]
            check(
                all(
                    (r["input_sha"], r["tokens_sha"])
                    == (ref["input_sha"], ref["ora"][0]["tokens_sha"])
                    for r in group
                ),
                "Changed loop input",
            )
            if batch == 223:
                match = all(stability.grade({**q, "expected": value}, r) for r in group)
                trace_match = None
            else:
                start = 4 if batch == 228 else 0
                baseline = ref["ora"][start : start + 3 : 2]
                match = len(set(map(stability.signature, group + baseline))) == 1
                trace_match = all(
                    r["trace"] == baseline[0]["trace"] for r in group + baseline
                )
            stats[q["id"]] = {
                "matched": match,
                "trace_matched": trace_match,
                "answers": [r["text"] for r in group],
            }
        results[str(batch)] = stats
    return results


def assemble(folder):
    raw, logs = {}, {}
    for name in RUNS:
        raw[name] = ex.lines((folder / (name + ".jsonl")).read_bytes())
        log = (folder / (name + ".err")).read_text(encoding="utf-8")
        logs[name] = extract_log(log)
    rows, joined = reconstruct(raw, logs)
    stats = report(rows)
    split = {}
    for batch in BATCHES:
        log = (folder / f"split-{batch}.err").read_text(encoding="utf-8")
        split[str(batch)] = {
            "replies": ex.lines((folder / f"split-{batch}.jsonl").read_bytes()),
            "log": extract_log(log),
            "limits": re.findall(r"llama_context: n_u?batch += (\d+)", log),
        }
    stats["split"] = split_test(rows, split)
    files = {
        "checkpoints.jsonl": joined,
        "checkpoints-checks.json": [logs],
        "checkpoints-split.json": [split],
        "checkpoints-scores.json": [stats],
    }
    check(not any((folder / f).exists() for f in files), "Use a fresh output folder")
    for path, data in files.items():
        with (folder / path).open("xb") as file:
            file.write(ex.encode(data))
    print(stats["predictions"])


def verify():
    data = read("checkpoints.jsonl")
    logs = json.loads(read("checkpoints-checks.json"))
    check(set(logs) == set(RUNS), "Missing log")
    raw = {name: [] for name in RUNS}
    for r in ex.lines(data):
        name = f"{r['arm']}-{r['checkpoints']}"
        raw[name].append(
            {
                k: v
                for k, v in r.items()
                if k not in ("arm", "prompt", "expected", "form", "chunks", "restored")
            }
        )
    rows, joined = reconstruct(raw, logs)
    check(ex.encode(joined) == data, "Changed checkpoint records")
    partial = json.loads(read("checkpoints-interrupted.json"))
    check(
        len(partial) == 6
        and ex.sha(ex.encode(partial))
        == "f6a1c7d6b576120c71221945502ebfc6e5b0e31e99636eb9cd04e032e32f85a5",
        "Changed interrupted stream",
    )
    check(partial == raw["gsq-32"][:6], "Check interrupted GSQ replies")
    stats = report(rows)
    stats["split"] = split_test(rows, json.loads(read("checkpoints-split.json")))
    check(
        ex.encode([stats]) == read("checkpoints-scores.json"),
        "Changed checkpoint scores",
    )
    return rows, stats


def compare_probes(on, off):
    """Match actual inputs but allow the server to decline prompt reuse."""
    groups = stability.matched_probes(on, off, allow_miss=True)
    stats = {}
    for name, record, (fresh, repeats) in zip(
        ("on", "off"), (on, off), groups, strict=True
    ):
        pairs = [record["pairs"][i] for i in (0, 3)]
        stats[name] = {
            "reused": [p["cached"] for p in pairs],
            "changes": sum(p["changed"] for p in pairs),
            "fresh_variants": len(set(map(stability.signature, fresh))),
            "cut": sum(r["finish"] == "length" for r in fresh + repeats),
        }
    a, b = (side[0] for side in groups)
    changed = stability.signature(a[0]) != stability.signature(b[0])
    stable = all(stats[k]["fresh_variants"] == 1 for k in ("on", "off"))
    complete = all(r["finish"] == "stop" for r in a + b)
    stats["fresh"] = (
        "inconclusive"
        if not stable or not complete
        else "changed"
        if changed
        else "same"
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    job = commands.add_parser("run")
    job.add_argument("arm", choices=ARMS)
    job.add_argument("count", type=int, choices=SETTINGS)
    job.add_argument("model", type=Path)
    job.add_argument("out", type=Path)
    job.add_argument("--server", default="llama-server")
    job.add_argument(
        "--batch", type=int, choices=BATCHES, help="separate two-loop split test"
    )
    commands.add_parser("assemble").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        collect(args)
    else:
        assemble(args.folder)


if __name__ == "__main__":
    main()
