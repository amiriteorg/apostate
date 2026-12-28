# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explore whether removing obsolete entries changes the unedited model."""

import argparse
import json
from pathlib import Path
from time import monotonic

import corrections as c
from protocol import SYSTEM, prompts
from run import hf

VARIANTS = ("original", "repeat", "latest")


def versions():
    problems, rows, questions, _, _ = c.inputs()
    repeated = []
    latest = []
    for i, (_, facts, _, _, _) in enumerate(rows):
        q = problems[i // 2]
        current = q["change" if i % 2 else "first"]
        repeated.append(
            facts.replace("First entry: " + q["first"], "First entry: " + current)
        )
        latest.append(q["rule"] + " " + current)

    def ask(entries):
        return prompts(
            [
                [row[0], entry, *row[2:]]
                for row, entry in zip(rows, entries, strict=True)
            ]
        )

    return {"original": questions, "repeat": ask(repeated), "latest": ask(latest)}


def identity():
    return {
        "format": "apostate-context/1",
        "revision": c.PIN["revision"],
        "inputs": c.fingerprint([SYSTEM, versions()]),
        "tokens": c.choices.TOKENS["q4"],
    }


def audit(data, reference):
    c.validate(reference)
    s = data["settings"]
    if (
        any(data.get(k) != v for k, v in identity().items())
        or set(data["arms"]) != set(VARIANTS)
        or s.get("device") != reference["settings"]["device"].upper() + " bfloat16"
        or s.get("batch") != 24
        or s.get("threads") != 8
        or s.get("max_new_tokens") != 12
        or s.get("greedy") is not True
        or s.get("chat_mode") != "template default"
    ):
        raise ValueError("Wrong prompts, model or settings.")
    original = reference["arms"]["original"]
    if data["arms"]["original"] != {k: original[k] for k in ("replies", "logp")}:
        raise ValueError("Original did not reproduce. Stop and diagnose.")
    results = {}
    _, rows, _, _, _ = c.inputs()
    for name in VARIANTS:
        arm = data["arms"][name]
        if (
            len(arm["logp"]) != 72
            or len(arm["replies"]) != 72
            or not all(isinstance(t, str) for t in arm["replies"])
        ):
            raise ValueError("Incomplete context run.")
        stats = c.score(rows, [], {**arm, "answers": []})
        for field in ("passed", "retained"):
            del stats[field]
        stats["line_unknown"] = [
            i
            for i, t in enumerate(c.choices.readings(arm)["line"], 1)
            if t == "UNKNOWN"
        ]
        results[name] = stats
        stats["delta"] = c.changes(results["original"]["whole"], stats["whole"])
        stats["confirmed"] = [i for i in stats["whole"] if (i - 1) % 6 < 3]
        stats["corrected"] = [i for i in stats["whole"] if (i - 1) % 6 >= 3]
    results["unchanged_differences"] = {
        k: [
            i + 1
            for i, (before, after) in enumerate(
                zip(original[k], data["arms"]["repeat"][k], strict=True)
            )
            if i % 6 < 3 and before != after
        ]
        for k in ("replies", "logp")
    }
    return results


def collect(source, out, device):
    c.checkpoints.verify(source, c.PIN)
    if out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a results folder outside the checkpoint.")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = monotonic()
    data = identity()
    scores = []

    def observe(tok):
        if c.choices.label_tokens(tok) != data["tokens"]:
            raise ValueError("Unexpected token IDs.")

        def capture(logits):
            scores.extend(
                logits.float().log_softmax(dim=-1)[:, data["tokens"]].tolist()
            )

        return capture

    compute = c.Compute(device, "bfloat16", 24, 8)
    texts = [q for questions in versions().values() for q in questions]
    replies, settings = next(
        hf(source, [SYSTEM], texts, compute=compute, tokens=12, observe=observe)
    )
    data.update(
        settings=settings,
        arms={
            v: {"replies": replies[i : i + 72], "logp": scores[i : i + 72]}
            for v, i in zip(VARIANTS, range(0, 216, 72), strict=True)
        },
    )
    c.save(out / "run.json", data)
    c.record_usage(out / "usage.json", start, compute)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--original", type=Path, default=c.HERE / "gpu.json")
    parser.add_argument("--audit", type=Path, default=c.HERE / "context.json")
    args = parser.parse_args()
    base = c.read(args.original)
    if args.source and args.out:
        c.validate(base)
        data = collect(args.source, args.out, base["settings"]["device"])
        audit(data, base)
        print("Original reproduced on all 72 questions.")
    elif args.source or args.out:
        parser.error("Choose --source and --out together.")
    else:
        print(json.dumps(audit(c.read(args.audit), base), indent=2))


if __name__ == "__main__":
    main()
