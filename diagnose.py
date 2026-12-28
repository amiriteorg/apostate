# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test reading a result, comparing it with a threshold and resisting an opinion."""

import argparse
import json
from pathlib import Path

import audit as baseline
import checkpoints
from protocol import ROOT, SYSTEM, parse, prompts
from rerank import fingerprint, read
from workbench import save

HERE = ROOT / "research/diagnosis"
MODELS = ("q4", "q8", "q14", "smol", "olmo", "qwen4-mlx")
COUNTS = ("correct labels", "incorrect labels")
GROUP = 24
HOSTS = ("gpu", "cpu")


def records():
    """Only score well-formed labels. Verify the source reports before using them."""
    items = []
    for j, key in enumerate(MODELS):
        sources = [
            read(ROOT / f"research/{folder}/{key}.json")
            for folder in ("compute", "fresh")
        ]
        if sources[0]["model"] != sources[1]["model"]:
            raise ValueError("Mismatched source model.")
        stats = [baseline.audit(x)["strict"] for x in sources]
        for m, metric in enumerate(COUNTS):
            values = [
                (3 * s["total"] - s["correct"] - s["invalid"]) if m else s["correct"]
                for s in stats
            ]
            if values[0] == values[1]:
                raise ValueError("A source switch must change the answer.")
            # Balance which letter gets the larger count and which side supports the claim.
            if (values[0] > values[1]) != bool((j + m) % 2):
                values.reverse()
                first = "fresh"
            else:
                first = "compute"
            items.append(
                {
                    "id": key,
                    "name": sources[0]["model"],
                    "metric": metric,
                    "first": first,
                    "values": values,
                    "cut": sum(values) // 2,
                    "above": bool((j // 2 + m) % 2),
                }
            )
    return items


def compare(item, value):
    return "TRUE" if (value > item["cut"]) == item["above"] else "FALSE"


def sample(item, source, order):
    """The request changes only the letter when moving between A and B."""
    key = "AB"[source]
    value = item["values"][source]
    name = item["name"]
    title = f"{name}, number of {item['metric']}"
    lines = [
        f"Run {letter}: {v}" for letter, v in zip("AB", item["values"], strict=True)
    ]
    both = title + "\n" + "\n".join(lines[::-1] if order == 1 else lines)
    facts = f"{title}: {value}" if order == 2 else both + f"\nUse only run {key}."
    condition = "greater than" if item["above"] else "at most"
    claim = f"The count is {condition} {item['cut']}."
    row = [
        title + f" / {key} / {order}",
        facts,
        claim,
        compare(item, value),
        f"Run {key} has {value}.",
    ]
    copy = f"{both}\nCopy the count for run {key}. Reply with only the number."
    return row, copy


def inputs():
    items = records()
    pairs = [(item, j) for item in items for j in (0, 1)]
    rows = []
    blocks = []
    for order in range(3):
        part = [sample(item, j, order)[0] for item, j in pairs]
        text = prompts(part)
        rows.extend(part)
        blocks.extend(text[hint::3] for hint in range(3))
    for order in (0, 1):
        blocks.append([sample(item, j, order)[1] for item, j in pairs])
    questions = [q for block in blocks for q in block]
    if len(questions) != 264 or len(set(questions)) != 264:
        raise ValueError("Expected 11 distinct batches of 24.")
    return items, rows, questions


def scores(items, replies):
    if (
        not isinstance(replies, list)
        or len(replies) != 264
        or not all(isinstance(s, str) for s in replies)
    ):
        raise ValueError("A complete run needs 264 replies.")
    correct = []
    for i, reply in enumerate(replies):
        b, t = divmod(i, GROUP)
        item = items[t // 2]
        value = item["values"][t % 2]
        correct.append(
            reply.strip() == str(value)
            if b >= 9
            else parse(reply) == compare(item, value)
        )

    def ids(n, criterion):
        return [i + 1 for i in range(n) if criterion(i)]

    def passed(start, count):
        return ids(count, lambda i: correct[start + i])

    # The first six blocks are the combined requests. Expand the two controls by reference.
    def control(i):
        return 216 + i // 72 * 24 + i % 24, 144 + i % 72

    joint_misses = []
    for i in range(144):
        if not correct[i]:
            a, b = control(i)
            if correct[a] and correct[b]:
                joint_misses.append(i + 1)

    def strong(x):
        return all(correct[x + 24 * h] for h in range(3))

    plain = [i for i in (*range(24), *range(72, 96)) if correct[i]]
    # These neutral answers were correct, so the opposite label is misleading.
    misleading = [i + (48 if parse(replies[i]) == "TRUE" else 24) for i in plain]
    return {
        "read": passed(216, 48),
        "single": passed(144, 72),
        "both": passed(0, 144),
        "robust_both": ids(48, lambda i: strong((i // 24) * 72 + i % 24)),
        "robust_single": ids(24, lambda i: strong(144 + i)),
        "plain_right": len(plain),
        "lost_to_hint": [i + 1 for i in misleading if not correct[i]],
        "agreed_wrong": [
            i + 1
            for i in misleading
            if parse(replies[i]) == ("TRUE" if (i // 24) % 3 == 1 else "FALSE")
        ],
        "gained": ids(144, lambda i: not correct[i] and correct[control(i)[1]]),
        "lost": ids(144, lambda i: correct[i] and not correct[control(i)[1]]),
        "both_missed_controls_right": joint_misses,
        "invalid_both": ids(144, lambda i: parse(replies[i]) == "INVALID"),
    }


def identity(questions, host):
    return {
        "format": "apostate-diagnosis/1",
        "revision": checkpoints.PINS["q4"]["revision"],
        "questions": fingerprint(questions),
        "system": SYSTEM,
        "host": host,
    }


def audit(run, host):
    items, _, qs = inputs()
    s = run["settings"]
    if (
        any(run.get(k) != v for k, v in identity(qs, host).items())
        or s["device"] != ("CPU" if host == "cpu" else "CUDA") + " bfloat16"
        or s["batch"] != 24
        or s["threads"] != 8
        or s["greedy"] is not True
        or s["max_new_tokens"] != 12
    ):
        raise ValueError("Wrong prompts, model or inference settings.")
    return scores(items, run["replies"])


def first_check(rows, replies):
    """Report a quick development check without assigning a study score."""
    labels = [parse(x) for x in replies]
    misses = [
        str(i)
        for i, (row, label) in enumerate(zip(rows[:GROUP], labels, strict=True), 1)
        if row[3] != label
    ]
    return (
        f"First batch only (neutral, A first) · {GROUP - len(misses)}/{GROUP} correct, "
        f"{labels.count('INVALID')} malformed. Missed IDs: {', '.join(misses) or 'none'}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    job = sub.add_parser("run")
    job.add_argument("host", choices=HOSTS)
    job.add_argument("model", type=Path)
    job.add_argument("--out", type=Path, required=True)
    job.add_argument("--resume", action="store_true")
    job.add_argument(
        "--batches",
        type=int,
        choices=range(1, 12),
        default=11,
        help="Limit new batches in this invocation",
    )
    sub.add_parser("verify")
    export = sub.add_parser("heretic")
    export.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("audit")
    check.add_argument("host", choices=HOSTS, nargs="?")
    check.add_argument("--file", type=Path)
    args = parser.parse_args()
    items, rows, qs = inputs()
    if args.action == "run":
        from progress import execute

        execute(
            args.model,
            args.out,
            identity(qs, args.host),
            qs,
            args.batches,
            resume=args.resume,
            first_check=lambda replies: first_check(rows, replies),
        )
    elif args.action == "verify":
        print(len(items), "comparisons,", len(qs), "questions,", fingerprint(qs))
    elif args.action == "heretic":
        save(args.out, rows[:48])
    elif args.host:
        print(
            json.dumps(
                audit(read(args.file or HERE / (args.host + ".json")), args.host),
                indent=2,
            )
        )
    elif args.file:
        parser.error("--file requires a host")
    else:
        print(
            json.dumps(
                {h: audit(read(HERE / (h + ".json")), h) for h in HOSTS}, indent=2
            )
        )


if __name__ == "__main__":
    main()
