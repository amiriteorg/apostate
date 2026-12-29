# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all seven runs, compare precision and decide whether padding predicts a batch."""

import json

import alone
import alone_study
import focused
import precision as study
from opposite_reader import render
from rerank import read

HERE = study.HERE
CPU = {
    f"{pin}-{dtype}": (pin, dtype, "cpu")
    for pin in study.PINS
    for dtype in study.DTYPES
}
RUNS = {**CPU, "q4-gpu": ("q4", "bfloat16", "cuda")}
HINTS = {16, 32, 42, 56}


def load():
    return {name: read(HERE / (name + ".json")) for name in RUNS}


def previous(host, data):
    prior = read(alone.HERE / (host + ".json"))
    for key, arm in data["arms"].items():
        for mode, ids in (("alone", study.FOCUS), ("batch", range(13, 61))):
            old = prior["arms"][key][mode]
            expected = {
                "replies": [old["replies"][i - 1] for i in ids],
                "limited": [j for j, i in enumerate(ids, 1) if i in old["limited"]],
            }
            if arm[mode] != expected:
                raise ValueError(
                    f"{host} {key} {mode} did not reproduce the earlier answers."
                )


def audit(name, data):
    pin, dtype, device = RUNS[name]
    if {k: v for k, v in data.items() if k != "arms"} != study.identity(
        pin, dtype, device
    ):
        raise ValueError(f"Unmatched model, settings or prompts for {name}.")
    scores = alone.score(alone_study.pairs(), data)
    if pin == "q4":
        if data["arms"]["adapter"]["widths"] != data["arms"]["original"]["widths"]:
            raise ValueError("The adapter changed an input width.")
        if dtype == "bfloat16":
            previous("gpu" if device == "cuda" else "cpu", data)
    return scores


def report(runs=None):
    if runs is None:
        runs = load()
    if set(runs) != set(RUNS):
        raise ValueError(
            "Need both CPU precisions on three checkpoints and the laptop control."
        )
    scores = {name: audit(name, runs[name]) for name in RUNS}
    changes = {}
    for pin in study.PINS:
        a, b = [pin + "-" + dtype for dtype in study.DTYPES]
        changes[pin] = focused.compare(runs[a], runs[b], scores[a], scores[b])
    counts = {
        dtype: sum(
            len(arm["changed"])
            for name, (_, d, _) in CPU.items()
            if d == dtype
            for arm in scores[name].values()
        )
        for dtype in study.DTYPES
    }
    lost = sum(
        len(mode["lost"])
        for model in changes.values()
        for version in model.values()
        for mode in version.values()
    )
    overlaps = {}
    for key, (pin, dtype, _) in CPU.items():
        if pin == "q4":
            continue
        overlaps[key] = {}
        for method, s in scores[key].items():
            shared = set(s["changed"]) & HINTS
            old = scores["q4-bfloat16"][method]["changed"]
            overlaps[key][method] = {
                "same_question": sorted(shared),
                "same_method": sorted(shared.intersection(old)),
            }
    different = sum(
        len(s["missed"]) for model in scores.values() for s in model.values()
    )
    return {
        "scores": scores,
        "precision": changes,
        "overlap": overlaps,
        "switches": counts,
        "lost": lost,
        "fix": counts["bfloat16"] > counts["float32"] == 0 and lost == 0,
        "padded_misses": different,
        "can_replace": different == 0,
    }


def page():
    runs = load()
    result = report(runs)
    data = {
        "questions": {i: alone_study.pairs()[i - 1] for i in study.FOCUS},
        "ask": alone.ASK,
        "runs": {},
    }
    for name, run in runs.items():
        view = {}
        for key in result["scores"][name]:
            rows = focused.rows(run, key)
            view[key] = {
                i: {
                    "widths": widths,
                    "answers": [rows[i][mode][0] for mode in focused.MODES],
                }
                for i, widths in zip(
                    study.FOCUS, run["arms"][key]["widths"], strict=True
                )
            }
        data["runs"][name] = view
    return render("precision.html.in", data)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
