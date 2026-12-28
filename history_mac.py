# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exploratory Qwen4 comparison. Keep this out of the preregistered two-host result."""

import argparse
import json
from pathlib import Path
from time import monotonic

import history
import shift
from progress import publish
from rerank import fingerprint, read

METHODS = ("original", "instruction")


def reference():
    base = read(shift.HERE / "mac.json")
    shift.verified(base, "mac")
    rows, other = history.inputs()
    if shift.questions()[0] != shift.prompts(rows):
        raise ValueError("The original Mac prompts differ.")
    return base, rows, other


def identity(base):
    return {
        "format": "apostate-history-mac/1",
        "baseline": fingerprint(base),
        "reversed": history.DIGEST,
        "settings": shift.mac_settings(),
    }


def audit(data):
    base, rows, other = reference()
    if set(data["arms"]) != set(METHODS) or any(
        data[k] != v for k, v in identity(base).items()
    ):
        raise ValueError("Wrong baseline, prompts or Mac settings.")
    results = {}
    for name in METHODS:
        arm = data["arms"][name]
        previous = base["arms"][name]
        if arm["replay"] != previous:
            raise ValueError(
                "The original answers, stop flags or token scores changed."
            )
        new = arm["reversed"]
        limits = new["length_limited"]
        if (
            new["system"] != previous["system"]
            or new["answers"] != []
            or not isinstance(limits, list)
            or not all(type(v) is int and 1 <= v <= 72 for v in limits)
            or sorted(set(limits)) != limits
            or not isinstance(new["replies"], list)
            or not all(isinstance(v, str) for v in new["replies"])
            or not isinstance(new["logp"], list)
        ):
            raise ValueError("Wrong instruction, limits or answers.")
        results[name] = history.compare(rows, other, previous, new)
    return results


def run(source, out):
    base, rows, other = reference()

    def experiment(answer, settings, start, mx):
        if settings != base["settings"]:
            raise ValueError("Use the original MLX settings.")
        data = {**identity(base), "arms": {k: {} for k in METHODS}}
        for label, questions in (
            ("replay", shift.prompts(rows)),
            ("reversed", shift.prompts(other)),
        ):
            for name in METHODS:
                scores = []

                def observe(v, scores=scores):
                    scores.append([v[i].item() for i in base["tokens"]])

                system = base["arms"][name]["system"]
                texts, limits = answer(questions, system, observe)
                result = {
                    "system": system,
                    "replies": texts,
                    "logp": scores,
                    "answers": [],
                    "length_limited": limits,
                }
                publish(out / f"{name}-{label}.json", result)
                if label == "replay" and result != base["arms"][name]:
                    raise ValueError(
                        "Original did not reproduce. Stop before reversal."
                    )
                data["arms"][name][label] = result
        audit(data)
        publish(
            out / "usage.json",
            {
                "seconds": round(monotonic() - start, 3),
                "device": "Metal",
                "mlx_peak_bytes": mx.get_peak_memory(),
            },
        )
        publish(out / "run.json", data)

    shift.qwen4.run(source, out, experiment=experiment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.source and args.out and not args.audit:
        run(args.source, args.out)
    elif not args.source and not args.out:
        print(
            json.dumps(audit(read(args.audit or history.HERE / "mac.json")), indent=2)
        )
    else:
        parser.error("Pass --source and --out to run, or --audit to score.")
