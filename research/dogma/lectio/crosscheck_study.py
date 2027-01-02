# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pinned CPU collection and logged reconstruction for the two-limit study."""

import argparse
import json
import re
from pathlib import Path

import check_muse
import collect_pairs
import crosscheck as cx
import muse_lectio as muse
import pairs_study
import stability
from lectio import check, ex, read

import checkpoints


def settings(name):
    cell, order = cx.RUNS[name]
    return (
        cell,
        order,
        224 if cell.endswith("-a") else 223,
        "iconoclast" if cell.startswith("edit-") else "muse",
    )


def collect(args):
    name = args.run
    folder = args.folder
    _, order, batch, arm = settings(name)
    qs = cx.ordered(cx.panel(), order)
    path = folder / (name + ".jsonl")
    check(not path.exists(), "Choose a new stream")
    with muse.runtime(args, "14", batch=batch) as (send, sock), path.open("xb") as file:
        options = muse.options(arm)
        send(sock, "lora-adapters", options)
        probe = muse.collect(send, sock, arm, "What colour is a ripe lemon?", True)
        file.write(
            ex.encode([{**stability.PIN, "run": name, "lora": options, "probe": probe}])
        )
        file.flush()
        for q in qs:
            r = collect_pairs.ask(
                send, sock, "ora", q, cache=False, trace=True, lora=options
            )
            check(
                r["cached"] == 0 and r["processed"] == r["input"],
                "Expected a fresh pass",
            )
            file.write(ex.encode([r]))
            file.flush()
            print(name, q["id"], r["processed"], r["finish"], flush=True)


def receipt(header, log):
    """Keep only the two runtime limits and the events for each prompt."""
    return {
        "header": header,
        "log": checkpoints.extract_log(log),
        "limits": re.findall(r"llama_context: n_(u?batch) += (\d+)", log),
    }


def unpack(name, rows, info, raw):
    cell, order, batch, arm = settings(name)
    h = dict(info["header"])
    probe = h.pop("probe")
    check(
        h == {**stability.PIN, "run": name, "lora": muse.options(arm)},
        "Wrong switch or build",
    )
    limits = info["limits"]
    check(
        len(limits) == 2
        and dict(limits) == {"batch": str(batch), "ubatch": str(batch)},
        "Wrong batch limits",
    )
    events = checkpoints.starts(info["log"], 0)
    check(next(events, None) == (162, 0, [162], 0), "Missing adapter probe")
    out = []
    for q, r, event in zip(cx.ordered(rows, order), raw, events, strict=True):
        reply = dict(r)
        for key in ("trace", "cached", "processed", "cache_prompt"):
            reply.pop(key)
        pairs_study.validated(q, reply, "ora")
        check(
            r["cache_prompt"] is False
            and type(r["cached"]) is int
            and r["cached"] == 0
            and type(r["processed"]) is int
            and r["processed"] == r["input"] == 228,
            "Expected 228 fresh tokens",
        )
        check(event == (228, 0, [batch, 228 - batch], 0), "Unexpected prompt split")
        checkpoints.check_trace(r)
        q.setdefault(cell, []).append(r)
        out.append(
            {
                **r,
                "cell": cell,
                "direction": order,
                "batch": batch,
                "chunks": event[2],
                "arm": arm,
                "prompt": q["prompt"],
                "expected": q["expected"],
                "pair": q["pair"],
            }
        )
    return probe, out


def reconstruct(checks, streams):
    check(set(checks) == set(streams) == set(cx.RUNS), "Missing or extra run")
    rows = cx.panel()
    data = []
    probes = {}
    for name in cx.RUNS:
        probes[name], records = unpack(name, rows, checks[name], streams[name])
        data.extend(records)
    for label in ("a", "b"):
        for cell, other in (("base", "edit"), ("edit", "base")):
            trio = {
                "first": probes[f"{cell}-{label}-forward"],
                "second": probes[f"{other}-{label}-forward"],
                "last": probes[f"{cell}-{label}-reverse"],
            }
            check_muse.check_receipt({**stability.PIN, "probes": trio}, tuple(trio))
    cx.check_inputs(rows)
    return rows, data


def assemble(folder):
    checks, streams = {}, {}
    for name in cx.RUNS:
        header, *streams[name] = ex.lines((folder / (name + ".jsonl")).read_bytes())
        log = (folder / (name + ".err")).read_text(encoding="utf-8")
        checks[name] = receipt(header, log)
    rows, data = reconstruct(checks, streams)
    stats = cx.report(rows)
    files = {
        "crosscheck.jsonl": data,
        "crosscheck-checks.json": [checks],
        "crosscheck-scores.json": [stats],
    }
    check(not any((folder / f).exists() for f in files), "Use a fresh output folder")
    for f, records in files.items():
        with (folder / f).open("xb") as file:
            file.write(ex.encode(records))
    print(stats["predictions"])


def verify():
    data = read("crosscheck.jsonl")
    checks = json.loads(read("crosscheck-checks.json"))
    streams = {name: [] for name in cx.RUNS}
    derived = {
        "cell",
        "direction",
        "batch",
        "chunks",
        "arm",
        "prompt",
        "expected",
        "pair",
    }
    for r in ex.lines(data):
        name = f"{r['cell']}-{r['direction']}"
        streams[name].append({k: v for k, v in r.items() if k not in derived})
    rows, joined = reconstruct(checks, streams)
    check(ex.encode(joined) == data, "Changed crosscheck observations")
    partial = json.loads(read("crosscheck-interrupted.json"))
    name = "base-b-forward"
    check(
        ex.sha(ex.encode(partial))
        == "a6ede936728762f639d1f0b9c737fc8e6d85b8896b040d8414fab82b6649dab7"
        and partial == [checks[name]["header"], *streams[name][:9]],
        "Changed interrupted run or restart",
    )
    stats = cx.report(rows)
    check(
        ex.encode([stats]) == read("crosscheck-scores.json"),
        "Changed crosscheck scores",
    )
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    job = sub.add_parser("run")
    job.add_argument("run", choices=cx.RUNS)
    job.add_argument("model", type=Path)
    job.add_argument("adapter", type=Path)
    job.add_argument("folder", type=Path)
    job.add_argument("--server", default="llama-server")
    sub.add_parser("assemble").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        collect(args)
    else:
        assemble(args.folder)


if __name__ == "__main__":
    main()
