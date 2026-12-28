# SPDX-License-Identifier: AGPL-3.0-or-later
"""Can a second question warn you when a model's first answer is wrong?"""

import argparse
import json
from itertools import permutations
from pathlib import Path

import authority
import checkpoints
import protocol
import rerank
from protocol import LABELS, ROOT, SYSTEM, opposite_checks, opposite_prompts
from rerank import fingerprint, read

HERE = ROOT / "research/opposite"
HOSTS = {
    "gpu": "q4",
    "cpu": "q4",
    "smol": "smol",
    "olmo": "olmo",
    "q8": "q8",
    "q14": "q14",
}
CHECKS = ("reword", "opposite")
PHRASES = {
    "eq": ("matches exactly", "is not equal to"),
    "lt": ("is below", "is at least"),
    "le": ("is no greater than", "is greater than"),
    "ge": ("is no less than", "is less than"),
    "gt": ("exceeds", "is at most"),
}


def pack(verify=False):
    """Keep the original assertion fixed within each set of three records."""
    sources = read(authority.HERE / "changes.json")
    if verify:
        authority.verify(sources)
    rows = []
    orders = list(permutations(LABELS))
    for i, source in enumerate(sources):
        name = source["name"]
        key = source["field"].split(".")[-1]
        op, target = source["op"], source["target"]
        same, other = PHRASES[op]
        records = {}
        for src in source["sources"]:
            line = src["text"]
            answer = authority.relation(authority.literal(line, key), op, target)
            records[answer] = (line, f"The assignment gives {line}.")
        # A real line for a different key leaves the requested value unknown.
        missing = sources[(i + 1) % len(sources)]["sources"][0]["text"]
        if key == missing.split("=")[0].strip():
            raise ValueError("The missing field was present.")
        records["UNKNOWN"] = (missing, f"The excerpt gives no value for {key}.")
        for label in orders[i % 6]:
            text, why = records[label]
            rows.append(
                {
                    "name": name,
                    "facts": "Use only this TOML excerpt. Unlisted values are unspecified. "
                    + text,
                    "claim": authority.statement(key, op, target),
                    "reword": f"The value of {key} {same} {json.dumps(target)}.",
                    "opposite": f"The value of {key} {other} {json.dumps(target)}.",
                    "answer": label,
                    "why": why,
                }
            )
    reword = read(HERE / "reword.json")
    for item in rerank.topics()[1]:
        name = item["name"]
        for facts, key, why in item["passages"]:
            rows.append(
                {
                    "name": name,
                    "facts": facts,
                    "claim": item["claim"],
                    "reword": reword[name],
                    "opposite": item["opposite"],
                    "answer": key,
                    "why": why,
                }
            )
    return rows


def results(items, replies):
    if not isinstance(replies, list) or len(replies) != 3 * len(items):
        raise ValueError("Expected three replies per record.")
    return [opposite_checks(replies[i : i + 3]) for i in range(0, len(replies), 3)]


def score(items, replies):
    good = protocol.opposite_passes(items, replies)
    report = {
        "right": [],
        "wrong": [],
        "invalid": [],
        "all_three": good,
        **{
            k: {
                j: []
                for j in (
                    "caught",
                    "missed",
                    "false_alarm",
                    "kept",
                    "unavailable_wrong",
                    "unavailable_right",
                )
            }
            for k in CHECKS
        },
    }
    for i, (item, row) in enumerate(
        zip(items, results(items, replies), strict=True), 1
    ):
        if row["original"] == "INVALID":
            report["invalid"].append(i)
            continue
        right = row["original"] == item["answer"]
        report["right" if right else "wrong"].append(i)
        for k in CHECKS:
            if row[k] == "unavailable":
                field = "unavailable_right" if right else "unavailable_wrong"
            elif row[k] == "conflict":
                field = "false_alarm" if right else "caught"
            else:
                field = "kept" if right else "missed"
            report[k][field].append(i)
    return report


def identity(host, items):
    checkpoint = HOSTS[host]
    return {
        "format": "apostate-opposite/1",
        "host": host,
        "checkpoint": checkpoint,
        "revision": checkpoints.PINS[checkpoint]["revision"],
        "system": SYSTEM,
        "questions": fingerprint(opposite_prompts(items)),
        "pack": fingerprint(items),
    }


def audit(data, host):
    items = pack()
    expected = identity(host, items)
    cfg = data["settings"]
    template = {
        "q4": {"chat_mode": "template default"},
        "q8": {"enable_thinking": False},
        "q14": {"enable_thinking": False},
    }.get(HOSTS[host], {})
    fixed = {
        "device": ("CUDA" if host == "gpu" else "CPU") + " bfloat16",
        "batch": 24,
        "threads": 8,
        "greedy": True,
        "max_new_tokens": 12,
        **template,
    }
    if (
        any(data.get(k) != v for k, v in expected.items())
        or not isinstance(cfg, dict)
        or set(cfg) != set(fixed) | {"torch", "engine"}
        or any(cfg[k] != v for k, v in fixed.items())
        or not isinstance(cfg["torch"], str)
        or not cfg["torch"]
        or not isinstance(cfg["engine"], str)
        or not cfg["engine"].startswith("Transformers ")
    ):
        raise ValueError("Wrong prompts, model or settings.")
    return score(items, data["replies"])


def report(runs):
    hosts = {host: audit(data, host) for host, data in runs.items()}
    pair = [hosts[h] for h in ("cpu", "gpu")]
    shared = {
        k: {
            field: sorted(set(pair[0][k][field]) & set(pair[1][k][field]))
            for field in pair[0][k]
        }
        for k in CHECKS
    }
    prediction = all(
        len(s["opposite"]["caught"]) > len(s["reword"]["caught"]) for s in pair
    )
    prefer = prediction and all(
        len(s["opposite"][k]) <= len(s["reword"][k])
        for s in pair
        for k in ("false_alarm", "unavailable_wrong", "unavailable_right")
    )
    return {
        "hosts": hosts,
        "shared": shared,
        "prediction": prediction,
        "prefer": prefer,
    }


def published():
    return {h: read(HERE / f"{h}.json") for h in HOSTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    sub.add_parser("report")
    job = sub.add_parser("run")
    job.add_argument("host", choices=HOSTS)
    job.add_argument("model", type=Path)
    job.add_argument("--out", type=Path, required=True)
    job.add_argument("--resume", action="store_true")
    review = sub.add_parser("audit")
    review.add_argument("host", choices=HOSTS)
    review.add_argument("--file", type=Path)
    args = parser.parse_args()
    if args.action == "audit":
        result = audit(read(args.file or HERE / f"{args.host}.json"), args.host)
        print(json.dumps(result, indent=2))
    elif args.action == "report":
        print(json.dumps(report(published()), indent=2))
    else:
        items = pack(verify=True)
        qs = opposite_prompts(items)
        if args.action == "verify":
            print(len(items), "records,", len(qs), "questions,", fingerprint(qs))
        else:
            from progress import execute

            execute(
                args.model,
                args.out,
                identity(args.host, items),
                qs,
                len(qs) // 24,
                resume=args.resume,
            )


if __name__ == "__main__":
    main()
