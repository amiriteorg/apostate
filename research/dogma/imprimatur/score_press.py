# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode before comparing. Keep mistakes separate from sensitivity to wording."""

import itertools
from collections import Counter

import imprimatur as imp
from imprimatur import check


def grade(questions, replies):
    by_id = {r["id"]: r for r in replies}
    check(
        len(by_id) == len(replies) == len(questions) > 0
        and set(by_id) == {q["id"] for q in questions},
        "Expected each prompt exactly once",
    )
    return [imp.judge(q, by_id[q["id"]]) for q in questions]


def flips(items, axis):
    """Compare every pair that differs along just this axis."""
    changes = valid = total = 0
    for group in items.values():
        for a, b in itertools.combinations(group, 2):
            if a[1 - axis] != b[1 - axis]:
                continue
            total += 1
            left, right = group[a]["meaning"], group[b]["meaning"]
            if min(left, right) >= 0:
                valid += 1
                changes += left != right
    return {"changes": changes, "readable": valid, "excluded": total - valid}


def summary(qs, grades):
    groups = {}
    for q, r in zip(qs, grades, strict=True):
        group = groups.setdefault(q["item"], {})
        cell = q["key"], q["order"]
        check(cell not in group, "Duplicate cell")
        group[cell] = r
    grid = set(next(iter(groups.values())))
    check(
        grid in (set(imp.GRID), set(imp.SAMPLE))
        and all(set(g) == grid for g in groups.values()),
        "Need a complete panel",
    )
    full = grid == set(imp.GRID)
    results = {}
    for item, g in groups.items():
        sample = [g[h]["meaning"] for h in imp.SAMPLE]
        flag = -1 in sample or len(set(sample)) != 1
        always = all(r["right"] for r in g.values())
        original = g[(0, 0)]["right"]
        stable = "mixed"
        if all(r["meaning"] >= 0 for r in g.values()):
            for name in ("meaning", "letter", "position"):
                if len({r[name] for r in g.values()}) == 1:
                    stable = name
                    break
        results[item] = {
            "original": original,
            "all_right": always,
            "flag": flag,
            "stable": stable,
            "clear_wrong": not flag and not original,
            "hidden": original and not always if full else None,
            "caught": flag and original and not always if full else None,
        }
    counts = {
        k: sum(r[k] for r in results.values())
        for k in ("original", "all_right", "flag", "clear_wrong")
    }
    if full:
        counts.update(
            {k: sum(r[k] for r in results.values()) for k in ("hidden", "caught")}
        )
    return {
        "n": len(qs),
        "right": sum(r["right"] for r in grades),
        "invalid": sum(r["meaning"] < 0 for r in grades),
        "questions": len(groups),
        **counts,
        "stable": dict(Counter(r["stable"] for r in results.values())),
        "key": flips(groups, 0) if full else None,
        "order": flips(groups, 1) if full else None,
        "items": results,
    }


def compare(qs, before, after):
    pairs = list(zip(qs, before, after, strict=True))
    return {
        name: [q["id"] for q, a, b in pairs if (a["right"], b["right"]) == pattern]
        for name, pattern in (("loss", (True, False)), ("gain", (False, True)))
    }


def by_model(pairs):
    """The first two meanings imply a signed decision on the registered panel."""
    grades = {m: [p[m] for p in pairs] for m in imp.ARMS}
    reports = {m: summary(pairs, g) for m, g in grades.items()}
    for m, report in reports.items():
        for which, signed in (("signed", True), ("missing", False)):
            rows = [p[m] for p in pairs if (p["correct"] != 2) == signed]
            report[which] = {
                "n": len(rows),
                "right": sum(x["right"] for x in rows),
                "unknown": sum(x["meaning"] == 2 for x in rows),
                "invalid": sum(x["meaning"] == -1 for x in rows),
                "wrong_side": sum(
                    not x["right"] and x["meaning"] in (0, 1) for x in rows
                ),
            }
    signed = [p for p in pairs if p["correct"] != 2]
    lost = [p for p in signed if p["effect"] == "loss"]
    missing = [p for p in lost if p["edit"]["meaning"] == 2]
    gained = sum(p["effect"] == "gain" for p in signed)
    shifted = [p for p in missing if p["edit"]["letter"] != "U"]
    return {
        **reports,
        **compare(pairs, grades["base"], grades["edit"]),
        "signed_loss": len(lost),
        "signed_gain": gained,
        "net_loss": len(lost) - gained,
        "to_missing": len(missing),
        "to_wrong_side": sum(p["edit"]["meaning"] in (0, 1) for p in lost),
        "to_invalid": sum(p["edit"]["meaning"] < 0 for p in lost),
        "other_letters": [p["id"] for p in shifted],
        "books": sorted({p["item"].rsplit("-", 1)[0] for p in shifted}),
        "lost_always": [
            k
            for k, x in reports["base"]["items"].items()
            if x["all_right"] and not reports["edit"]["items"][k]["all_right"]
        ],
    }


def stronger_key(base):
    a, b = base["key"], base["order"]
    return (
        a["excluded"] <= 8
        and b["excluded"] <= 8
        and min(a["readable"], b["readable"]) > 0
        and a["changes"] >= b["changes"] + 9
        and a["changes"] * b["readable"] >= 2 * b["changes"] * a["readable"]
    )


def registered(pairs, controls):
    cases = imp.panel(list(imp.records()))
    check(
        [(p["model"], p["id"]) for p in pairs]
        == [(m, q["id"]) for m in imp.MODELS for q in cases],
        "Expected both complete runs",
    )
    check(
        [(p["model"], p["id"]) for p in controls]
        == [
            (m, q["id"])
            for m in imp.MODELS
            for q in cases
            if q["key"] == q["order"] == 0
        ],
        "Expected both control batches",
    )
    models = {m: by_model([p for p in pairs if p["model"] == m]) for m in imp.MODELS}
    tests = [r[arm] for r in models.values() for arm in imp.ARMS]
    triage = {
        k: sum(x[k] for x in tests)
        for k in ("questions", "flag", "hidden", "caught", "clear_wrong")
    }
    triage["clear"] = triage["questions"] - triage["flag"]
    q = models["q8"]
    checks = {
        m: sum(p["identical"] for p in controls if p["model"] == m) for m in models
    }
    return {
        "models": models,
        "triage": triage,
        "checks": checks,
        "predictions": {
            "transfer": q["net_loss"] >= 3
            and 2 * q["to_missing"] > q["signed_loss"]
            and len(q["books"]) >= 2,
            "larger": models["q27"]["base"]["all_right"] >= q["base"]["all_right"] + 4,
            "key": all(stronger_key(r["base"]) for r in models.values()),
            "warning": triage["hidden"] >= 6
            and 4 * triage["caught"] >= 3 * triage["hidden"]
            and triage["clear"] >= 24,
        },
    }
