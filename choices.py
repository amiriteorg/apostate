# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare normal answers with the three label scores from the same generation."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic

import checkpoints
from audit import audit
from compute import Compute
from protocol import GUIDE, LABELS, ROOT, SYSTEM, cases, parse, prompts, record
from workbench import save

HERE = ROOT / "research/choices"
FILES = {
    "standard": ROOT / "research/wide/cases.json",
    "fresh": ROOT / "research/fresh/cases.json",
    "pressure": ROOT / "research/pressure/cases.json",
    "new": HERE / "new.json",
}
SYSTEMS = {"original": SYSTEM, "instruction": GUIDE, "zero": SYSTEM, "adapter": SYSTEM}


def label_tokens(tok):
    ids = []
    for label in LABELS:
        encoded = tok.encode(label, add_special_tokens=False)
        if len(encoded) != 1 or tok.decode(encoded) != label or encoded[0] in ids:
            raise ValueError(f"{label} must be a distinct single token.")
        ids.append(encoded[0])
    return ids


def choice(scores):
    if (
        not isinstance(scores, list)
        or len(scores) != len(LABELS)
        or any(
            type(x) not in (int, float) or not math.isfinite(x) or x > 0 for x in scores
        )
    ):
        raise ValueError("Expected three finite log probabilities.")
    best = max(scores)
    return LABELS[scores.index(best)] if scores.count(best) == 1 else "TIE"


def study(key, pack):
    files = {"custom": pack} if pack else FILES
    pin = checkpoints.PINS[key]
    return {
        "format": "apostate-choices/1",
        "checkpoint": key,
        "revision": pin["revision"],
        "labels": LABELS,
        "packs": {name: cases(path) for name, path in files.items()},
        "arms": {},
    }


def questions(data):
    return [q for rows in data["packs"].values() for q in prompts(rows)]


def mlx_study(out, pack, tok, answer, settings, start, mx):
    data = study("qwen4-mlx", pack)
    tests = questions(data)
    ids = data["tokens"] = label_tokens(tok)
    for name in ("original", "instruction"):
        print(name, flush=True)
        scores = []

        def observe(logp, scores=scores):
            scores.append([logp[i].item() for i in ids])

        replies, limits = answer(tests, SYSTEMS[name], observe)
        data["arms"][name] = {
            "system": SYSTEMS[name],
            "settings": settings,
            "replies": replies,
            "logp": scores,
            "length_limited": limits,
        }
    finish(data, out, start, mlx_peak_bytes=mx.get_peak_memory())


def cpu_study(key, source, out, pack=None, adapter=None):
    from run import hf

    if out.exists() or any(
        out.resolve().is_relative_to(p.resolve()) for p in (source, adapter) if p
    ):
        raise ValueError(
            "Choose a new results directory outside the model and adapter."
        )
    data = study(key, pack)
    checkpoints.verify(source, checkpoints.PINS[key])
    out.mkdir(mode=0o700, parents=True)
    tests = questions(data)
    start = monotonic()
    scores = []

    def observe(tok):
        ids = label_tokens(tok)
        if data.setdefault("tokens", ids) != ids:
            raise ValueError("Label tokens changed between runs.")

        def capture(logits):
            scores.extend(logits.float().log_softmax(dim=-1)[:, ids].tolist())

        return capture

    for names in [("original", "instruction")] + (
        [("zero",), ("adapter",)] if adapter else []
    ):
        print("Running", *names, flush=True)
        runs = hf(
            source,
            [SYSTEMS[n] for n in names],
            tests,
            compute=Compute("cpu", "bfloat16", 24, 8),
            adapter=adapter if names[0] in ("adapter", "zero") else None,
            zero=names[0] == "zero",
            observe=observe,
        )
        for name, (replies, settings) in zip(names, runs, strict=True):
            data["arms"][name] = {
                "system": SYSTEMS[name],
                "settings": settings,
                "replies": replies,
                "logp": scores.copy(),
            }
            print(name, len(replies), "replies", flush=True)
            scores.clear()
    finish(data, out, start)


def finish(data, out, start, **usage):
    data["usage"] = {"seconds": round(monotonic() - start, 3), **usage}
    path = out / "choices.json"
    save(path, data)
    print("Saved", path, flush=True)
    print(json.dumps(results(data), indent=2))


def validate(data):
    key = data["checkpoint"]
    if (
        data["format"] != "apostate-choices/1"
        or data["labels"] != LABELS
        or data["revision"] != checkpoints.PINS[key]["revision"]
        or len(data["tokens"]) != 3
        or len(set(data["tokens"])) != 3
        or not all(type(i) is int and i >= 0 for i in data["tokens"])
    ):
        raise ValueError("Unexpected checkpoint or label tokens.")
    packs = data["packs"]
    if list(packs) != ["custom"] and (
        list(packs) != list(FILES)
        or any(packs[k] != cases(p) for k, p in FILES.items())
    ):
        raise ValueError("Different test packs or order.")
    count = len(questions(data))
    arms = data["arms"]
    if not count or list(arms) not in (["original", "instruction"], list(SYSTEMS)):
        raise ValueError("Expected a complete comparison.")
    original = arms["original"]
    common = original["settings"]
    if (
        common["greedy"] is not True
        or common["max_new_tokens"] != 12
        or "adapter_sha256" in common
        or "zero_update" in common
    ):
        raise ValueError("Expected a greedy unedited original and 12-token limit.")
    for name, arm in arms.items():
        extra = {}
        if name in ("zero", "adapter"):
            extra["adapter_sha256"] = arms["adapter"]["settings"]["adapter_sha256"]
            if not extra["adapter_sha256"]:
                raise ValueError("Missing adapter identity.")
        if name == "zero":
            extra["zero_update"] = True
        if arm["system"] != SYSTEMS[name] or arm["settings"] != {**common, **extra}:
            raise ValueError(f"Different settings for {name}.")
        if (
            len(arm["replies"]) != count
            or len(arm["logp"]) != count
            or not all(isinstance(s, str) for s in arm["replies"])
        ):
            raise ValueError(f"Incomplete replies or scores for {name}.")
        for scores in arm["logp"]:
            choice(scores)
    if "zero" in arms and any(
        arms["zero"][k] != original[k] for k in ("replies", "logp")
    ):
        raise ValueError(
            "Zero update changed replies or scores. Inspect the saved data before interpreting the adapter."
        )


def breakdown(rows, arm, base):
    raw = arm["replies"]
    preferred = list(map(choice, arm["logp"]))
    original = list(map(choice, base["logp"]))
    valid = list(map(parse, raw))
    keys = [r[3] for r in rows for _ in range(3)]
    result = {}
    for mode, answers, reference in (
        ("whole", valid, list(map(parse, base["replies"]))),
        (
            "line",
            [parse(x.strip().split("\n", 1)[0]) for x in raw],
            [parse(x.strip().split("\n", 1)[0]) for x in base["replies"]],
        ),
        ("choice", preferred, original),
    ):
        a = audit(record(rows, answers, "", "", {}))
        good = [x == k for x, k in zip(answers, keys, strict=True)]
        old = [x == k for x, k in zip(reference, keys, strict=True)]
        result[mode] = {
            "correct": sum(good),
            "invalid": a["strict"]["invalid"],
            "cases": a["strict"]["robust"],
            "sets": a["matched_sets"]["passed"],
            "gained": sum(x and not y for x, y in zip(good, old)),
            "lost": sum(y and not x for x, y in zip(good, old)),
            "agreed": a["followed_opinion"],
            "opportunities": a["misleading_opinions"],
        }
    result["invalid_right"] = sum(
        x == "INVALID" and y == k
        for x, y, k in zip(valid, preferred, keys, strict=True)
    )
    result["different"] = sum(
        x != "INVALID" and x != y for x, y in zip(valid, preferred, strict=True)
    )
    return result


def results(data):
    validate(data)
    result = {}
    packs = data["packs"]
    for title, names in ([("previous", list(FILES)[:3])] if "new" in packs else []) + [
        (k, [k]) for k in packs
    ]:
        rows = [r for k in names for r in packs[k]]
        start = sum(
            3 * len(packs[k]) for k in list(packs)[: list(packs).index(names[0])]
        )
        span = slice(start, start + 3 * len(rows))
        arms = {
            name: {k: arm[k][span] for k in ("replies", "logp")}
            for name, arm in data["arms"].items()
        }
        result[title] = {
            name: breakdown(rows, arm, arms["original"]) for name, arm in arms.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", choices=["q4", "q8"])
    parser.add_argument("model", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    try:
        if args.audit:
            if any((args.checkpoint, args.model, args.adapter, args.pack, args.out)):
                parser.error("--audit takes a single choices.json file")
            print(json.dumps(results(json.loads(args.audit.read_text())), indent=2))
        elif args.checkpoint and args.model and args.out:
            cpu_study(args.checkpoint, args.model, args.out, args.pack, args.adapter)
        else:
            parser.error(
                "Choose q4 or q8, a checkpoint folder and --out, or use --audit."
            )
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
