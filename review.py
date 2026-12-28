# SPDX-License-Identifier: AGPL-3.0-or-later
"""Choose answers for human review without consulting their keys."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import checkpoints
import opposite
import protocol
from compute import Compute
from progress import publish
from rerank import fingerprint, read
from run import hf

HERE = protocol.ROOT / "research/review"
BUDGET = 12


def gap(pair):
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(
            isinstance(p, list)
            and len(p) == 2
            and type(p[0]) is int
            and p[0] >= 0
            and type(p[1]) in (float, int)
            and math.isfinite(p[1])
            for p in pair
        )
        or pair[0][0] == pair[1][0]
        or pair[0][1] < pair[1][1]
    ):
        raise ValueError(
            "Expected the two highest token IDs and scores in descending score order."
        )
    return pair[0][1] - pair[1][1]


def queues(questions, replies, pairs=None, conflicts=None):
    """Only original prompts, first replies and optional key-free signals."""
    n = len(questions)
    if (
        not n
        or len(set(questions)) != n
        or len(replies) != n
        or not all(isinstance(s, str) for s in replies)
    ):
        raise ValueError("Expected one reply per distinct question.")
    if pairs is None and conflicts is None:
        raise ValueError("Provide token scores or conflicts.")
    if pairs is not None and len(pairs) != n:
        raise ValueError("Missing or extra token scores.")
    if conflicts is not None and (
        len(conflicts) != n or any(type(c) is not bool for c in conflicts)
    ):
        raise ValueError("Expected one conflict flag per record.")
    invalid = [i for i, t in enumerate(replies, 1) if protocol.parse(t) == "INVALID"]
    bad = set(invalid)
    order = sorted(
        (i for i in range(1, n + 1) if i not in bad),
        key=lambda i: hashlib.sha256(questions[i - 1].encode()).digest(),
    )
    orders = {"hash": order}
    if pairs is not None:
        gaps = list(map(gap, pairs))
        orders["gap"] = sorted(order, key=lambda i: gaps[i - 1])
    if conflicts is not None:

        def priority(i):
            return not conflicts[i - 1]

        orders["conflict"] = sorted(order, key=priority)
        if pairs is not None:
            orders["combined"] = sorted(orders["gap"], key=priority)
    return {"invalid": invalid, "orders": orders}


def observe(pairs):
    def start(tok):
        def capture(logits):
            scores, ids = logits.float().topk(2, dim=-1)
            for tokens, values in zip(ids.tolist(), scores.tolist(), strict=True):
                pairs.append([[t, s] for t, s in zip(tokens, values, strict=True)])

        return capture

    return start


def source(host):
    items = opposite.pack()
    run = read(opposite.HERE / f"{host}.json")
    opposite.audit(run, host)
    return items, run


def identity(host, run):
    return {
        "format": "apostate-review-scores/1",
        "host": host,
        "replay": fingerprint(run),
    }


def replay(host, model, out):
    if out.exists() or out.resolve().is_relative_to(model.resolve()):
        raise ValueError("Use a new folder outside the checkpoint.")
    items, run = source(host)
    checkpoints.verify(model, checkpoints.PINS[run["checkpoint"]])
    compute = Compute("cuda" if host == "gpu" else "cpu", "bfloat16", 24, 8)
    qs = protocol.opposite_prompts(items)
    pairs = []
    start = monotonic()
    replies, settings = next(
        hf(
            model,
            [protocol.SYSTEM],
            qs,
            compute=compute,
            tokens=12,
            observe=observe(pairs),
        )
    )
    seconds = round(monotonic() - start, 3)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if (
        replies != run["replies"]
        or settings != run["settings"]
        or len(pairs) != len(qs)
    ):
        publish(
            out / "mismatch.json",
            {"settings": settings, "replies": replies, "pairs": pairs},
        )
        raise ValueError("Replay changed. See mismatch.json. Do not combine runs.")
    data = {**identity(host, run), "seconds": seconds, "pairs": pairs[::3]}
    audit(data, host)
    publish(out / "run.json", data)
    print(
        f"{len(replies)} replies reproduced. {len(data['pairs'])} score pairs saved in {seconds}s."
    )


def audit(data, host):
    items, run = source(host)
    expected = identity(host, run)
    if (
        any(data.get(k) != v for k, v in expected.items())
        or set(data) != set(expected) | {"seconds", "pairs"}
        or type(data["seconds"]) not in (int, float)
        or not math.isfinite(data["seconds"])
        or data["seconds"] <= 0
        or not isinstance(data["pairs"], list)
    ):
        raise ValueError("Wrong source run or invalid scores.")
    replies = run["replies"]
    warnings = [x["opposite"] == "conflict" for x in opposite.results(items, replies)]
    result = queues(
        protocol.opposite_prompts(items)[::3], replies[::3], data["pairs"], warnings
    )
    valid = result["orders"]["hash"]
    wrong = sorted(
        i
        for i in valid
        if protocol.parse(replies[3 * (i - 1)]) != items[i - 1]["answer"]
    )
    caught = {
        k: [i for i in ids[:BUDGET] if i in wrong]
        for k, ids in result["orders"].items()
    }
    return {
        **result,
        "wrong": wrong,
        "caught": caught,
        "expected": BUDGET * len(wrong) / len(valid),
    }


def report(runs):
    hosts = {h: audit(d, h) for h, d in runs.items()}
    a, b = [hosts[h]["caught"] for h in ("gpu", "cpu")]
    prediction = all(len(s["combined"]) > len(s["gap"]) for s in [a, b])
    shared = sorted(
        (set(a["combined"]) - set(a["gap"])) & (set(b["combined"]) - set(b["gap"]))
    )
    return {
        "hosts": hosts,
        "prediction": prediction,
        "shared_extra": shared,
        "prefer_extra": prediction and bool(shared),
    }


def published():
    return {h: read(HERE / f"{h}.json") for h in opposite.HOSTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    job = sub.add_parser("replay")
    job.add_argument("host", choices=opposite.HOSTS)
    job.add_argument("model", type=Path)
    job.add_argument("--out", type=Path, required=True)
    sub.add_parser("report")
    local = sub.add_parser(
        "local", help="Rank original replies from a local Transformers checkpoint."
    )
    local.add_argument("model", type=Path)
    local.add_argument("--adapter", type=Path)
    local.add_argument("--tokens", type=int, default=12)
    local.add_argument(
        "--opposite",
        action="store_true",
        help="Also ask the supplied opposite claim in a fresh conversation.",
    )
    local.set_defaults(hf=True, html=None)
    Compute.arguments(local)
    saved = sub.add_parser(
        "saved", help="Rank a saved opposite.py local or batch result by conflicts."
    )
    saved.add_argument("result", type=Path)
    saved.add_argument(
        "--only",
        type=int,
        help="Use the same record number as the original --only run.",
    )
    for cmd in (local, saved):
        cmd.add_argument(
            "--pack",
            type=Path,
            help="Local JSON cases or claims. Defaults to the 72 public claims.",
        )
        cmd.add_argument(
            "--out", type=Path, required=True, help="New private HTML file."
        )
    args = parser.parse_args()
    if args.action == "replay":
        replay(args.host, args.model, args.out)
    elif args.action == "report":
        print(json.dumps(report(published()), indent=2))
    else:
        import review_reader

        review_reader.private(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
