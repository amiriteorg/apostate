# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the two-record prompt, omit one sentence, or change its subject."""

import argparse
import json
from collections import Counter
from pathlib import Path

import either
from protocol import either_questions, parse
from rerank import fingerprint, read

HOSTS = ("gpu", "cpu")
VARIANTS = ("direct", "short", "author")
CUE = " The file does not specify which."
CONTROL = " The file does not specify authorship."


def questions():
    qs, keys, _ = either_questions(either.pack())
    base = qs[: len(keys)]
    if not all(q.count(CUE) == 1 for q in base):
        raise ValueError("The direct questions changed.")
    return (
        base
        + [q.replace(CUE, "") for q in base]
        + [q.replace(CUE, CONTROL) for q in base]
    )


def identity(host):
    if host not in HOSTS:
        raise ValueError("The wording study uses Qwen3 4B.")
    return {
        **either.identity(either.pack(), host),
        "format": "apostate-wording/1",
        "questions": fingerprint(questions()),
    }


def first(reply):
    return parse((reply.strip().splitlines() or [""])[0])


def audit(run, host, previous):
    items = either.pack()
    either.audit(previous, host, items)
    _, keys, sides = either_questions(items)
    n = len(keys)
    replies = run["replies"]
    if (
        any(run.get(k) != v for k, v in identity(host).items())
        or previous["settings"] != run["settings"]
        or not isinstance(replies, list)
        or len(replies) != 3 * n
        or not all(isinstance(s, str) for s in replies)
        or replies[:n] != previous["replies"][:n]
    ):
        raise ValueError(
            "Check settings, questions and the direct replay before interpreting results."
        )
    sides_ok = [
        parse(x) == key
        for x, key in zip(previous["replies"][2 * n :], sides, strict=True)
    ]
    result = {}
    for j, name in enumerate(VARIANTS):
        part = replies[j * n : (j + 1) * n]
        full = [parse(x) for x in part]
        line = [first(x) for x in part]
        row = either.summarize(full, keys, sides_ok)
        result[name] = row
        row["first"] = dict(Counter(line))
        row["first_correct"] = [
            i for i, (l, k) in enumerate(zip(line, keys, strict=True), 1) if l == k
        ]
        row["whole"] = dict(Counter(full))
        for field in ("right", "triples", "first_correct"):
            orig, new = set(result["direct"][field]), set(row[field])
            row[field + "_gained"] = sorted(new - orig)
            row[field + "_lost"] = sorted(orig - new)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    job = sub.add_parser("run")
    job.add_argument("host", choices=HOSTS)
    job.add_argument("model", type=Path)
    job.add_argument("--out", type=Path, required=True)
    job.add_argument("--resume", action="store_true")
    check = sub.add_parser("audit")
    check.add_argument("host", choices=HOSTS)
    check.add_argument("--file", type=Path)
    check.add_argument("--original", type=Path)
    args = parser.parse_args()
    if args.action == "audit":
        result = audit(
            read(args.file or either.HERE / f"wording-{args.host}.json"),
            args.host,
            read(args.original or either.HERE / f"{args.host}.json"),
        )
        print(json.dumps(result, indent=2))
    else:
        either.pack(verify=True)
        qs = questions()
        if args.action == "verify":
            print(len(qs), "questions,", fingerprint(qs))
        else:
            from progress import execute

            execute(
                args.model,
                args.out,
                identity(args.host),
                qs,
                len(qs) // 24,
                resume=args.resume,
            )


if __name__ == "__main__":
    main()
