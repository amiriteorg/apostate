# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the 24 selected, neutral inputs in isolation and compare with the full run."""

import argparse
import json
from pathlib import Path

import authority as a

HOSTS = ("gpu", "cpu", "mac")


def audit(host, study, original):
    a.audit(original, host)
    items, rows, all_questions = a.pack()
    ids, questions = a.neutral_inputs(rows, all_questions)
    expected = a.identity(items, questions, a.RUNS[host])
    expected["format"] = "apostate-isolated/1"

    def settings(x):
        return {k: v for k, v in x["settings"].items() if k != "length_limited"}

    replies = study["replies"]
    if (
        any(study[k] != v for k, v in expected.items())
        or settings(study) != settings(original)
        or not isinstance(replies, list)
        or len(replies) != 24
        or not all(isinstance(s, str) for s in replies)
    ):
        raise ValueError("Different settings, checkpoint, inputs or output count.")
    keys = {r["ids"]["selected_plain"]: r["key"] for r in rows}
    results = {"original": 0, "isolated": 0, "different": [], "gains": [], "losses": []}
    for i, reply in zip(ids, replies, strict=True):
        before = original["replies"][i]
        old = a.parse(before) == keys[i]
        new = a.parse(reply) == keys[i]
        results["original"] += old
        results["isolated"] += new
        if before != reply:
            results["different"].append(i + 1)
        if old != new:
            results["gains" if new else "losses"].append(i + 1)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    job = sub.add_parser("run")
    job.add_argument("host", choices=HOSTS)
    job.add_argument("model", type=Path)
    job.add_argument("--out", type=Path, required=True)
    replay = sub.add_parser("audit")
    replay.add_argument("host", choices=HOSTS, nargs="?")
    replay.add_argument("--short", type=Path, help="File from the 24-prompt job")
    replay.add_argument("--full", type=Path, help="File from the full job")
    args = parser.parse_args()
    if args.action == "run":
        a.run_model(args.model, args.out, args.host, isolated=True)
    else:
        if (args.short or args.full) and not args.host:
            parser.error("Provide a host with --short or --full.")
        results = {}
        for host in [args.host] if args.host else HOSTS:
            short = args.short or a.HERE / f"isolated-{host}.json"
            if not args.host and not short.exists():
                results[host] = {"status": "no separate run on file"}
                continue
            full = args.full or a.HERE / f"{host}.json"
            results[host] = audit(host, a.read(short), a.read(full))
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
