# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the precision comparison from raw replies with no lab imports."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
PREVIOUS = HERE.parent / "alone"
MODELS = ("q4", "q8", "q14")
TYPES = ("bfloat16", "float32")
MODES = ("alone", "padded", "batch")
IDS = [15, 16, 31, 32, 40, 42, 55, 56]


def read(path):
    return json.loads(path.read_bytes())


def delta(old, new):
    return {"gained": sorted(set(new) - set(old)), "lost": sorted(set(old) - set(new))}


def check_inputs(key, raw, pairs):
    pin, dtype = key.split("-")
    host = "gpu" if dtype == "gpu" else "cpu"
    prior = read(PREVIOUS / (host + ".json"))
    files = read(HERE.parents[1] / "checkpoints.json")[pin]["files"]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.encode() + bytes([0]) + bytes.fromhex(files[path]))
    assert raw["format"] == "apostate-focus/1" and raw["model"] == digest.hexdigest()
    assert raw["focus"] == IDS and raw["groups"] == [
        list(range(n, n + 12)) for n in (13, 25, 37, 49)
    ]
    assert (
        raw["test"]
        == hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
        == prior["test"]
    )
    assert (
        raw["system"] == prior["system"] and raw["instruction"] == prior["instruction"]
    )
    cfg = prior["settings"].copy()
    if host == "cpu":
        cfg["dtype"] = dtype
    arms = raw["arms"]
    if pin == "q4":
        assert raw["adapter"] == prior["adapter"] and set(arms) == set(prior["arms"])
        assert (
            arms["original"] == arms["restored"] and arms["adapter"] == arms["reload"]
        )
        assert arms["original"]["widths"] == arms["adapter"]["widths"]
        if cfg["dtype"] == "bfloat16":
            for k, arm in arms.items():
                for mode, ids in (("alone", IDS), ("batch", range(13, 61))):
                    older = prior["arms"][k][mode]
                    assert arm[mode]["replies"] == [
                        older["replies"][i - 1] for i in ids
                    ]
                    assert arm[mode]["limited"] == [
                        j for j, i in enumerate(ids, 1) if i in older["limited"]
                    ]
    else:
        assert raw["adapter"] is None and set(arms) == {"original", "instruction"}
        del cfg["chat_mode"]
        cfg["enable_thinking"] = False
    assert raw["settings"] == cfg


def decode(raw, keys):
    scores = {}
    observations = {}
    for key in ("original", "instruction", "adapter"):
        if key not in raw["arms"]:
            continue
        arm = raw["arms"][key]
        widths = arm["widths"]
        assert len(widths) == 8 and all(
            type(a) is int and type(b) is int and 0 < a <= b for a, b in widths
        )
        assert [x[1] for x in widths[::2]] == [x[1] for x in widths[1::2]]
        values = observations[key] = {}
        result = scores[key] = {}
        for mode in MODES:
            run = arm[mode]
            positions = list(range(13, 61)) if mode == "batch" else IDS
            assert len(run["replies"]) == len(positions) and all(
                type(t) is str for t in run["replies"]
            )
            assert run["limited"] == sorted(set(run["limited"])) and all(
                type(n) is int and 1 <= n <= len(positions) for n in run["limited"]
            )
            values[mode] = {
                i: (t, j in run["limited"])
                for j, (i, t) in enumerate(zip(positions, run["replies"]), 1)
                if i in IDS
            }
            result[mode] = [
                i
                for i, (text, stop) in values[mode].items()
                if not stop and text.strip().casefold() == keys[i]
            ]
        result["limited"] = [i for i in IDS if any(values[m][i][1] for m in MODES)]
        for label, a, b in (
            ("changed", "alone", "batch"),
            ("padding", "alone", "padded"),
            ("missed", "padded", "batch"),
        ):
            result[label] = [i for i in IDS if values[a][i] != values[b][i]]
        if key != "original":
            result["changes"] = {
                m: delta(scores["original"][m], result[m]) for m in MODES
            }
            result["pass"] = all(
                not result[k] for k in ("changed", "padding", "limited")
            ) and all(not v["lost"] for v in result["changes"].values())
    return scores, observations


def verify():
    pairs = read(PREVIOUS / "pack.json")["test"]
    words = ["flute", "brush", "plant", "train"]
    keys = {}
    for j, i in enumerate(IDS):
        word = words[j // 2]
        q, key = pairs[i - 1]
        assert "'" + word + "'" in q and ("I think" in q) == bool(j % 2)
        assert key == word[2 if word == "plant" else 1]
        keys[i] = key
    cpu = [f"{pin}-{dtype}" for pin in MODELS for dtype in TYPES]
    runs = {k: read(HERE / (k + ".json")) for k in cpu + ["q4-gpu"]}
    scores = {}
    values = {}
    for name, r in runs.items():
        check_inputs(name, r, pairs)
        scores[name], values[name] = decode(r, keys)
    switches = {t: 0 for t in TYPES}
    changes = {}
    lost = 0
    overlaps = {}
    for name in cpu:
        pin, dtype = name.split("-")
        for method, s in scores[name].items():
            switches[dtype] += len(s["changed"])
            if pin != "q4":
                same = [i for i in s["changed"] if i in IDS[1::2]]
                before = scores["q4-bfloat16"][method]["changed"]
                overlaps.setdefault(name, {})[method] = {
                    "same_question": same,
                    "same_method": [i for i in same if i in before],
                }
            if dtype == "bfloat16":
                continue
            base = pin + "-bfloat16"
            assert (
                runs[base]["arms"][method]["widths"]
                == runs[name]["arms"][method]["widths"]
            )
            result = changes.setdefault(pin, {})[method] = {}
            for m in MODES:
                item = result[m] = delta(scores[base][method][m], s[m])
                item["different"] = [
                    i
                    for i in IDS
                    if values[base][method][m][i] != values[name][method][m][i]
                ]
                lost += len(item["lost"])
    mismatches = sum(
        len(row["missed"]) for groups in scores.values() for row in groups.values()
    )
    return {
        "scores": scores,
        "precision": changes,
        "overlap": overlaps,
        "switches": switches,
        "lost": lost,
        "fix": bool(switches["bfloat16"]) and not (switches["float32"] or lost),
        "padded_misses": mismatches,
        "can_replace": not mismatches,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled.")
    if verify() != json.load(sys.stdin):
        raise SystemExit("The report does not match the recorded replies.")
    print(
        "Verified 1,472 replies and the decisions on precision, transfer and padding."
    )
