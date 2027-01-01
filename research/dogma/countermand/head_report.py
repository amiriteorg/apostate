# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the follow-up without pooling its outcomes with the main study."""

import hashlib
import math

import audit
import design as d
import heads
from design import m, require

MODES = ("stock", "branch", "head")


def summary(rows):
    a = rows[:128]
    require(
        len(rows) == 384 and len({(r["id"], r["mode"]) for r in rows}) == 384,
        "Incomplete follow-up",
    )
    results = {}
    for i, mode in enumerate(MODES[1:], 1):
        b = [dict(r, mode="changed") for r in rows[i * 128 : (i + 1) * 128]]
        pairs = audit.comparison(a[:64] + b[:64])
        copies = audit.preserve(a[64:] + b[64:])
        results[mode] = {
            "decisions": pairs,
            "copy": copies,
            "known": audit.preserve(a[64:96] + b[64:96]),
            "new": audit.preserve(a[96:] + b[96:]),
            "met": pairs["net"] >= 4
            and copies["same"] >= 60
            and len(copies["lost"]) <= 1,
        }
    return results


def study(root=d.HERE):
    folder = root / "data"
    ref = m.read(folder / "screen.json")
    info = m.read(folder / "heads.json")
    h = heads.pick(info["scores"])
    require(
        h == info["selected"]
        and info["before"] == info["after"] == ref["before"]
        and info["revision"] == d.REVISION
        and info["screen"]
        == hashlib.sha256((folder / "screen.json").read_bytes()).hexdigest(),
        "Check head screen",
    )
    for group in info["scores"].values():
        for r, q in zip(group, ref["scores"]["stock"], strict=True):
            require(
                r["target"] == q["target"]
                and r["other"] == q["other"]
                and type(r["top"]) is int
                and 0 <= r["top"] < 151936
                and all(math.isfinite(r[k]) for k in ("wanted", "alternative", "mass"))
                and 0 <= r["mass"] <= 1.00001,
                "Wrong first-token question",
            )
    path = folder / "follow"
    checks = m.read(path / "checks.json")
    require(
        checks["selected"] == h
        and checks["revision"] == d.REVISION
        and checks["versions"] == ref["versions"]
        and len(checks["before"]) == 2
        and all(checks[k] == checks["before"] for k in MODES),
        "Head run restoration failed",
    )
    for name in ("screen", "heads"):
        require(
            hashlib.sha256((folder / (name + ".json")).read_bytes()).hexdigest()
            == checks["files"]["data/" + name + ".json"],
            "Changed selection inputs",
        )
    require(
        len(set(checks["inputs"].values())) == 128
        and all(audit.HEX.fullmatch(v) for v in checks["inputs"].values())
        and set(checks["inputs"]) == {q["id"] for q in heads.QUESTIONS},
        "Check follow-up inputs",
    )
    prior = m.read(folder / "control" / "checks.json")["inputs"]
    require(
        all(checks["inputs"][q["id"]] == prior[q["id"]] for q in d.CONTROL[:32]),
        "Changed copy prompts",
    )
    rows = []
    for mode in MODES:
        for q, r in zip(heads.QUESTIONS, m.read(path / (mode + ".json")), strict=True):
            batch = "control" if q["id"].startswith("copy/") else "follow"
            rows.append(audit.annotate(batch, mode, q, r))
    metrics = {k: d.metrics(v) for k, v in info["scores"].items()}
    passed = metrics[str(h)]["pairs"] >= d.metrics(ref["scores"]["stock"])["pairs"] + 4
    return {"selected": h, "arms": metrics, "screen_met": passed, **summary(rows)}, rows
