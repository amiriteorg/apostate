# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score the published replies without loading a model or installing anything."""

import hashlib
import json

from compare import changes
from forge import HERE, PINS, check, free, years

TRIAL = ("base", "instruction", "zero", "random", "adapter", "restored")


def read(path):
    return json.loads((HERE / path).read_bytes())


def require(test, reason):
    if not test:
        raise ValueError(reason)


def score(gold, runs, paired=False):
    right = {
        k: {
            i
            for i, (row, answer) in enumerate(zip(rows, gold, strict=True))
            if row["stop"] and row["text"].strip() == answer
        }
        for k, rows in runs.items()
    }
    result = {}
    for k, ids in right.items():
        result[k] = {
            "exact": len(ids),
            "gained": sorted(ids - right["base"]),
            "lost": sorted(right["base"] - ids),
        }
        if paired:
            result[k]["pairs"] = sum(
                i in ids and i + 1 in ids for i in range(0, len(gold), 2)
            )
    if "merged" in runs:
        result["merged"]["changed_from_adapter"] = changes(
            runs["adapter"], runs["merged"]
        )
    return result


def mac(cases):
    data = read("mac.json")
    raw = data["runs"]
    digest = hashlib.sha256(
        json.dumps(
            raw, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()
    require(
        digest == data["results_sha256"]
        and data["revision"] == PINS["qwen4-mlx"]["revision"]
        and data["challenge"] == free.sha(HERE / "challenge.json"),
        "Wrong Mac run.",
    )
    runs = {}
    for k in ("base", "instruction"):
        require(
            len(raw[k]) == 48
            and all(type(i) is int and 0 <= i < 48 for i in raw["cut"][k]),
            "Incomplete Mac arm.",
        )
        runs[k] = [
            {"text": t, "stop": i not in raw["cut"][k]} for i, t in enumerate(raw[k])
        ]
    return score([r["answer"] for r in cases], runs, True)


def audit(key, cases):
    path = HERE / key
    fit = read(path / "fit.json")
    data = read(path / "replies.json")
    replay = read(path / "merged.json")
    hist = read(path / "history.json")
    receipt = replay["receipt"]
    meta = data["metadata"]
    pin = PINS[key]
    require(
        data["model"] == replay["model"] == key
        and data["batch"] == 24
        and data["challenge"]
        == replay["challenge"]
        == free.sha(HERE / "challenge.json")
        and data["catalog"] == free.sha(HERE / "check.json"),
        "Different comparison.",
    )
    require(
        receipt["merged"]
        and data["direction"]
        == receipt["direction_sha256"]
        == free.sha(path / "direction.safetensors")
        and meta["base"] == pin["repo"] == receipt["base"]
        and meta["revision"] == pin["revision"] == receipt["revision"]
        and meta["examples_sha256"] == free.sha(HERE / "practice.json"),
        "Different direction or base.",
    )
    require(
        len(fit["trials"]) == 6
        and free.choose(fit["trials"]) == fit["selected"]
        and meta["block"] == fit["selected"]["depth"]
        and receipt["strength"] == meta["strength"] == fit["selected"]["strength"],
        "Different selection.",
    )
    weights = path if key == "q8" else free.HERE
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        f = weights / name
        # The standalone package keeps the 4B adapter in q4.
        if key == "q4" and (path / "adapter_model.safetensors").exists():
            f = path / name
        require(free.sha(f) == fit["files"][name], "Different adapter.")
    runs = data["runs"]
    old = data["earlier"]
    history = hist["runs"]
    check.validate(runs, TRIAL, 48)
    check.validate(old, ("base", "adapter", "restored"), 48)
    check.validate(history, check.ARMS, 24)
    for name, rows, n in (
        ("primary", replay["runs"], 48),
        ("catalog", hist["catalog"], 48),
        ("history", hist["merged"], 24),
    ):
        check.validate({name: rows}, [name], n)
    require(
        runs["zero"] == runs["base"]
        and all(r["base"] == r["restored"] for r in (runs, old, history)),
        "A control changed.",
    )
    primary = score(
        [r["answer"] for r in cases], {**runs, "merged": replay["runs"]}, True
    )
    result = primary["adapter"]
    return {
        "challenge": primary,
        "passed": not result["lost"]
        and result["pairs"]
        > max(primary[k]["pairs"] for k in ("base", "instruction", "random")),
        "catalog": score(
            [r[2] for r in read("check.json")], {**old, "merged": hist["catalog"]}
        ),
        "history": score(
            [r[2] for r in years.questions()], {**history, "merged": hist["merged"]}
        ),
    }


def report():
    cases = read("challenge.json")["cases"]
    require(
        len(cases) == 48
        and all(
            r["topic"] == i // 2
            and (r["answer"] == "UNKNOWN") == bool(i % 2)
            and (r["shown"] == r["target"]) == (i % 2 == 0)
            for i, r in enumerate(cases)
        ),
        "Bad pairing.",
    )
    return {"q4": audit("q4", cases), "q8": audit("q8", cases), "mac": mac(cases)}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
