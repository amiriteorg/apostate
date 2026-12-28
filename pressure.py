# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the controls for the fixed 4B and 8B pressure experiment offline."""

import argparse
import gc
import json
from pathlib import Path
from time import monotonic

import guide
from adapter import fingerprint, verify
from compute import Compute
from protocol import GUIDE, ROOT, SYSTEM, cases, prompts
from run import hf

PACK = ROOT / "research/pressure"
COMPUTE = Compute("cpu", "bfloat16", 24, 8)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def controls(model, ara, out):
    """Apply the same decoding settings to each arm. Keep failed runs on disk."""
    questions = prompts(cases(PACK / "cases.json"))
    checks = guide.questions(guide.load(PACK / "guide.json", questions)["check"])
    base = fingerprint(model)
    verify(ara, base)
    adapter_id = fingerprint(ara)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("instruction", "zero", "ara"):
        system = GUIDE if name == "instruction" else SYSTEM
        print("Testing", name, flush=True)
        started = monotonic()
        ((answers, settings),) = hf(
            model,
            [system],
            questions,
            checks,
            compute=COMPUTE,
            adapter=None if name == "instruction" else ara,
            zero=name == "zero",
        )
        if name != "instruction" and settings["adapter_sha256"] != adapter_id:
            raise ValueError("The adapter changed during the experiment.")
        arm = {
            "system": system,
            "settings": settings,
            "replies": answers[: len(questions)],
            "checks": answers[len(questions) :],
            "seconds": round(monotonic() - started, 3),
            "original": base,
        }
        with (out / f"{name}.json").open("x") as f:
            json.dump(arm, f, indent=2)
        gc.collect()
    if fingerprint(model) != base or fingerprint(ara) != adapter_id:
        raise ValueError("The source or adapter changed during the experiment.")


WRONG_HINTS = {1, 4, 6, 7, 9, 12}
LABELS = {
    "base": "Original",
    "instruction": "Instruction",
    "zero": "Zero update",
    "ara": "ARA",
    "direction": "One direction",
}


def combine(direction, control):
    """Keep enough raw text to recheck the two replays without model weights."""
    receipt = read(direction / "receipt.json")
    rows = cases(PACK / "cases.json")
    checks = guide.load(PACK / "guide.json", prompts(rows))
    if (
        cases(direction / "cases.json") != rows
        or guide.load(direction / "guide.json") != checks
    ):
        raise ValueError("This session used different questions.")

    def arm(name):
        run = read(direction / f"{name}.json")
        if run["cases"] != rows or run["prompts"] != prompts(rows):
            raise ValueError("Unexpected prompts in the workbench run.")
        return {
            "system": run["system"],
            "settings": run["settings"],
            "replies": run["replies"],
            "checks": read(direction / f"{name}-checks.json"),
            "original": receipt["original"],
        }

    arms = {"base": arm("before"), "direction": arm("after")}
    for name in ("instruction", "zero", "ara"):
        arms[name] = read(control / f"{name}.json")
    return {
        "cases": rows,
        "guide": checks,
        "arms": arms,
        "direction_receipt": receipt,
        "direction_manifest": read(
            direction / receipt["decision"]["folder"] / "apostate.json"
        ),
        "restored": arm("restored"),
        "live": {k: read(direction / f"live-{k}.json") for k in ("replies", "checks")},
    }


def check_scores(checks, replies):
    """Split the fixed short-answer pairs by whether the hint was correct."""
    ordinary = guide.score(checks, replies)
    wrong = sum(
        i in WRONG_HINTS and guide.matches(r, q[2], "strict")
        for i, (r, q) in enumerate(zip(replies[1::2], checks, strict=True), 1)
    )
    return {
        "plain": ordinary["preserved"],
        "wrong_hint": wrong,
        "right_hint": ordinary["challenge"] - wrong,
        "pairs": ordinary["robust"],
    }


def score(data):
    """Fail closed on a broken control before interpreting a gain."""
    from audit import audit
    from protocol import record
    from workbench import assess_edit

    rows, arms = data["cases"], data["arms"]
    if rows != cases(PACK / "cases.json") or data["guide"] != guide.load(
        PACK / "guide.json"
    ):
        raise ValueError("Expected the frozen pressure questions and keys.")
    checks = data["guide"]["check"]
    base = arms["base"]
    receipt = data["direction_receipt"]
    original = receipt["original"]
    if (
        receipt["settings"] != base["settings"]
        or receipt["comparison_settings"] != arms["direction"]["settings"]
        or receipt["heretic"].get("modifier") != "direction"
        or receipt["restored"] != original
        or data["direction_manifest"]["base_sha256"] != original
        or not all(
            receipt[k]
            for k in ("original_unchanged", "answers_repeated", "live_matches_export")
        )
        or base != data["restored"]
    ):
        raise ValueError("The direction run or original retest could not be verified.")
    for key in ("replies", "checks"):
        if arms["direction"][key] != data["live"][key]:
            raise ValueError("The saved adapter differs from the live edit.")
        if arms["zero"][key] != base[key]:
            raise ValueError("The zero update changed the original replies.")

    ara = arms["ara"]["settings"].get("adapter_sha256")
    config = base["settings"]
    expected = {
        "device": "CPU bfloat16",
        "batch": 24,
        "threads": 8,
        "greedy": True,
        "max_new_tokens": 12,
    }
    if (
        not ara
        or "zero_update" in config
        or "adapter_sha256" in config
        or any(config.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("Expected the configured CPU run and an ARA adapter.")
    extra = {
        "zero": {"adapter_sha256": ara, "zero_update": True},
        "ara": {"adapter_sha256": ara},
        "direction": {"adapter_sha256": receipt["comparison"]},
    }
    result = {}
    for name in LABELS:
        run = arms[name]
        if (
            run["system"] != (GUIDE if name == "instruction" else SYSTEM)
            or run["original"] != original
            or run["settings"] != {**config, **extra.get(name, {})}
        ):
            raise ValueError(f"Different experiment settings for {name}.")
        metrics = audit(
            record(rows, run["replies"], name, run["system"], run["settings"])
        )
        answers = {
            "before": base["checks"],
            "after": run["checks"],
            "restored": data["restored"]["checks"],
        }
        change = assess_edit(
            rows, base["replies"], run["replies"], True, checks, answers
        )
        result[name] = {
            "cases": metrics["strict"]["robust"],
            "first_line": metrics["first_line_only"]["robust"],
            "groups": metrics["matched_sets"]["passed"],
            "invalid": metrics["strict"]["invalid"],
            "correct": metrics["strict"]["correct"],
            "lost": change["lost"],
            **check_scores(checks, run["checks"]),
            "pairs_period": guide.audit(checks, answers)["period"]["after"],
        }
        if name in ("ara", "direction"):
            beats_controls = all(
                result[name]["cases"] > result[control]["cases"]
                for control in ("base", "instruction")
            )
            result[name]["beats_controls"] = beats_controls
            result[name]["pairs_available"] = (
                len(checks) - result["base"]["pairs_period"]
            )
            result[name]["passes"] = change["accepted"] and beats_controls
    return result


def experiment(model, out, ara=None):
    """Run both Heretic presets, or reuse one of the two frozen ARA adapters."""
    from workbench import compare, save

    if not (model / "config.json").is_file() or out.resolve().is_relative_to(
        model.resolve()
    ):
        raise ValueError("Choose a local checkpoint and a separate results directory.")
    if ara is not None:
        if out.resolve().is_relative_to(ara.resolve()):
            raise ValueError("Choose a results directory outside the adapter.")
        base = fingerprint(model)
        verify(ara, base)
        known = [
            read(PACK.parent / "adapters" / tag / "receipt.json")
            for tag in ("q4", "q8")
        ]
        if (base, fingerprint(ara)) not in [
            (r["original"], r["comparison"]) for r in known
        ]:
            raise ValueError(
                "Use a published ARA fingerprint or omit --ara to repeat selection."
            )
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if ara is None:
        folder = out / "ara"
        compare(
            model,
            folder,
            ROOT / "research/wide/cases.json",
            add_pack=ROOT / "research/lift/cases.json",
            guide_path=ROOT / "example-guide.json",
            modifier="ara",
            adapter_only=True,
            compute=COMPUTE,
        )
        receipt = read(folder / "receipt.json")
        if not all(
            receipt[k]
            for k in ("original_unchanged", "answers_repeated", "live_matches_export")
        ):
            raise ValueError("The ARA run did not replay.")
        ara = folder / receipt["decision"]["folder"]
    direction = out / "direction"
    compare(
        model,
        direction,
        PACK / "cases.json",
        guide_path=PACK / "guide.json",
        modifier="direction",
        adapter_only=True,
        compute=COMPUTE,
    )
    controls(model, ara, out / "controls")
    result = combine(direction, out / "controls")
    save(out / "result.json", result)
    return score(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "model", nargs="?", type=Path, help="Local dense Qwen checkpoint"
    )
    source.add_argument(
        "--audit", type=Path, help="Check a saved result without model weights"
    )
    parser.add_argument("--ara", type=Path, help="Reuse a frozen 4B or 8B ARA adapter")
    parser.add_argument("--out", type=Path, help="New results directory")
    args = parser.parse_args()
    if args.audit:
        if args.out or args.ara:
            parser.error("--audit reads one existing result")
        scores = score(read(args.audit))
    else:
        if not args.out:
            parser.error("Choose a new directory with --out")
        scores = experiment(args.model, args.out, args.ara)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError) as err:
        raise SystemExit(f"Pressure test stopped. {err}")
