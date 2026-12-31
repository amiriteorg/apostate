# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the saved greedy paths and read all results without PyTorch."""

import json
import math

import paths
import study


def read(raw, pins, partial=False):
    if not raw.endswith(b"\n"):
        raise ValueError("Incomplete last batch")
    header, *logs = map(json.loads, raw.splitlines())
    if (
        header["files"] != pins
        or type(header["full"]) is not bool
        or len(logs) > 8
        or (not partial and len(logs) != 8)
    ):
        raise ValueError("Different checkpoint, protocol or batch count")
    jobs = list(study.tasks())
    results = {name: [] for name in study.MODELS}
    direct = {name: 0 for name in study.MODELS}
    for b, item in enumerate(logs):
        todo = jobs[8 * b : 8 * b + 8]
        if (
            item["batch"] != b
            or item["keys"] != [t["key"] for t in todo]
            or len(item["tokens"]) != 8
            or any(type(n) is not int or not 1 <= n <= 384 for n in item["tokens"])
            or len(item["base"]) != 8
            or len(bytes.fromhex(item["prefill"])) != 32
            or not math.isfinite(item["seconds"])
            or item["seconds"] <= 0
            or item["peak_kib"] <= 0
        ):
            raise ValueError("Invalid batch")
        for mode in study.MODELS:
            seen = mode in item
            need = (
                header["full"]
                or b % 4 == 0
                or mode == "base"
                or any(paths.split(r["trace"], mode) is not None for r in item["base"])
            )
            if need and not seen:
                raise ValueError("A required direct run is missing")
            if seen:
                direct[mode] += len(todo)
            for t, base, reply in zip(
                todo, item["base"], item.get(mode, item["base"]), strict=True
            ):
                pos = paths.verify(base, reply, mode)
                results[mode].append(
                    {
                        "key": t["key"],
                        "model": mode,
                        "ids": reply["ids"],
                        "text": reply["text"],
                        "stop": reply["stop"],
                        "direct": seen,
                        "first_change": None if pos is None else pos + 1,
                    }
                )
    return results, logs, direct


def report(runs, logs, direct):
    out = study.analyze(runs)
    out["execution"] = {
        "direct": direct,
        "same_path": {m: len(runs[m]) - n for m, n in direct.items()},
        "seconds": round(sum(b["seconds"] for b in logs), 3),
        "peak_kib": max(b["peak_kib"] for b in logs),
        "steps": sum(len(r["ids"]) for r in runs["base"]),
    }
    out["changed"] = {
        m: [
            {"key": r["key"], "position": r["first_change"]}
            for r in runs[m]
            if r["first_change"] is not None
        ]
        for m in study.MODELS[1:]
    }
    return out


def decode(tokenizer, runs):
    for rows in runs.values():
        for row in rows:
            text = tokenizer.decode(
                row["ids"][:-1] if row["stop"] else row["ids"],
                skip_special_tokens=False,
            )
            if text != row["text"]:
                raise ValueError("Text does not match tokens")


def verify(folder, *, partial=False):
    import generate

    return read((folder / "run.jsonl").read_bytes(), generate.pin(), partial)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=study.HERE)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args()
    runs, logs, direct = verify(args.folder, partial=args.partial)
    if args.tokenizer:
        from tokenizers import Tokenizer

        decode(Tokenizer.from_file(str(args.tokenizer / "tokenizer.json")), runs)
        print("Decoded and checked the saved token IDs.")
    print("Batches", len(logs), "answers", len(runs["base"]) * 3, "direct", direct)
    if not args.partial:
        print(json.dumps(report(runs, logs, direct), indent=2))
