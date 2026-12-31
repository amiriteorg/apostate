# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute the reported changes and check the recorded reloads without PyTorch."""

import math

import design

import evidence


def outcomes(logs, updates, params):
    rows = evidence.flatten(logs)
    if set(updates) != {*(str(k) for k in design.SCALES), "constant", "random"}:
        raise ValueError("Check comparisons")
    all_ids = {"base": [r["top"] for r in rows]}
    for name, scores in updates.items():
        if not all(type(v) in (float, int) and math.isfinite(v) for v in scores):
            raise ValueError("Invalid correction")
        all_ids[name] = [
            design.decide(r["other"], r["best"], y)
            for r, y in zip(rows, scores, strict=True)
        ]
    scale = str(params["scale"])
    all_ids["scruple"] = all_ids[scale]
    return all_ids


def assess(ids):
    rows = design.splits()["test"]
    methods = {k: v[108:192] for k, v in ids.items()}
    methods["guide"] = ids["base"][192:]
    base, edit = methods["base"], methods["scruple"]
    if any(
        a != b and design.UNKNOWN not in (a, b) for a, b in zip(base, edit, strict=True)
    ):
        raise ValueError("Changed the preferred alternative")
    scores = {name: design.metrics(v, rows) for name, v in methods.items()}

    def diff(old, new):
        return sorted(set(scores[new]["complete"]) - set(scores[old]["complete"]))

    def misses(before, after):
        return design.losses(before, after, rows)

    lost = misses(base, edit)
    lost_supported = [
        r["key"] for r in rows[:72] if r["key"] in lost and r["target"] != "UNKNOWN"
    ]
    lost_controls = [r["key"] for r in rows[72:] if r["key"] in lost]
    unsupported = [
        r["key"]
        for r, a, b in zip(rows, base, edit, strict=True)
        if r["target"] == "UNKNOWN"
        and design.label(a) not in ("A", "B")
        and design.label(b) in ("A", "B")
    ]
    beats = {
        m: len(scores["scruple"]["complete"]) > len(scores[m]["complete"])
        for m in ("guide", "constant", "random")
    }
    passed = (
        len(diff("base", "scruple")) - len(diff("scruple", "base")) >= 2
        and scores["scruple"]["unsupported"] < scores["base"]["unsupported"]
        and not unsupported
        and not lost_supported
        and not lost_controls
    )
    return {
        "scores": scores,
        "topics_gained": diff("base", "scruple"),
        "topics_lost": diff("scruple", "base"),
        "fixed": misses(edit, base),
        "lost": lost,
        "lost_supported": lost_supported,
        "new_unsupported": unsupported,
        "lost_controls": lost_controls,
        "prediction": passed,
        "more_complete_than": beats,
    }, methods


def checks(folder, logs, ids):
    trace = design.read(folder / "head.json")
    full = design.read(folder / "live.json")
    for i, (r, t) in enumerate(zip(logs, trace["checks"], strict=True)):
        if (
            r["logits"] != t["base"]
            or t["base"] != t["disabled"]
            or t["top"] != ids["scruple"][12 * i : 12 * i + 12]
            or len(bytes.fromhex(t["adapter"])) != 32
        ):
            raise ValueError("Invalid head replay")
    if [r["batch"] for r in full["checks"]] != [9, 15]:
        raise ValueError("Expected the first two new topics and all new controls")
    for r in full["checks"]:
        saved = trace["checks"][r["batch"]]
        if any(saved[key] != r[key] for key in ["adapter", "disabled"]):
            raise ValueError("Live reload mismatch")
    return {
        "head_positions": 12 * len(trace["checks"]),
        "full_positions": 12 * len(full["checks"]),
        "head_seconds": trace["seconds"],
        "full_seconds": sum(r["seconds"] for r in full["checks"]),
    }


def analyze(folder=design.HERE):
    logs, data = evidence.cached(folder)
    params = design.read(folder / "adapter/fit.json")
    if params["features"] != design.digest(data[: 108 * design.WIDTH * 2]) or params[
        "repeated_scores"
    ] != evidence.baseline(logs):
        raise ValueError("Check earlier evidence")
    for name, digest in params["files"].items():
        if design.digest((folder / "adapter" / name).read_bytes()) != digest:
            raise ValueError(name)
    updates = design.read(folder / "adjusted.json")
    ids = outcomes(logs, updates, params)
    stats, methods = assess(ids)
    stats["reload"] = checks(folder, logs, ids)
    stats["seconds"] = round(sum(r["seconds"] for r in logs), 3)
    stats["peak_kib"] = max(r["peak_kib"] for r in logs)
    stats["fit"] = params
    stats["pilot"] = {
        k: sum(design.errors(v[84:108], design.splits()["pilot"]))
        for k, v in ids.items()
    }
    return stats, methods, updates, logs, data
