# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regrade two Litany runs. A gain on one question never erases a loss on another."""

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import run_edit as plan
from run_edit import check, l

# isort: split
import measure

HERE = Path(__file__).resolve().parent
POSITION = ("tokens", "input", "width", "slot")
OUTPUT = ("text", "finish", "ids", "first", "logits", "log_z")
MODELS = ("base", "edit")


def read(name):
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            return z.read(name)
    return (HERE / name).read_bytes()


def lines(data):
    return [json.loads(v) for v in data.splitlines() if v.strip()]


def encode(rows):
    return "".join(l.c.compact(x) + "\n" for x in rows).encode()


def retest(pairs):
    """Keep the key and previous answers out of the model input."""
    cases = [
        {k: x[k] for k in ("id", "prompt", "expected", "pattern") if k in x}
        for x in pairs
        if x["effect"] == "loss"
    ]
    return {"prompts.jsonl": encode(measure.tasks(cases)), "key.jsonl": encode(cases)}


def transition(before, after):
    if before:
        return "kept" if after else "loss"
    return "gain" if after else "miss"


def compare(questions, base, edit, *, research=False):
    """Join by ID and prompt digest. Derive every grade from the supplied text."""
    runs = (base, edit)
    grades = [measure.grade(questions, rows) for rows in runs]
    lookup = [{r["id"]: r for r in rows} for rows in runs]
    matched = []
    for q in questions:
        k = q["id"]
        form, case = k.split("/", 1)
        pair = {
            **q,
            "form": form,
            "case_id": case,
            "prompt_sha": l.c.digest(q["prompt"]),
        }
        for name, run, grade in zip(MODELS, lookup, grades, strict=True):
            r = run[k]
            if "prompt" in r:
                check(r["prompt"] == q["prompt"], "Changed prompt text " + k)
            if research:
                for key in POSITION:
                    check(
                        r[key] == pair.setdefault(key, r[key]),
                        "Changed " + key + " " + k,
                    )
            pair[name] = {
                **{field: r[field] for field in (OUTPUT if research else OUTPUT[:2])},
                **grade[k],
            }
        pair["effect"] = transition(pair["base"]["correct"], pair["edit"]["correct"])
        matched.append(pair)
    # This also rejects incomplete grids and computes Litany's original guard.
    change = measure.compare_runs(*grades)
    panels = [measure.report(g) for g in grades]
    return matched, {
        "all": totals(matched),
        "grid": totals([x for x in matched if x["form"] in l.CELLS]),
        "controls": totals([x for x in matched if x["form"] in l.ANCHORS]),
        "layouts": {
            f: totals([x for x in matched if x["form"] == f])
            for f in panels[0]["formats"]
        },
        "always": {
            m: p["coverage"]["always"] for m, p in zip(MODELS, panels, strict=True)
        },
        "lost_always": change["lost_always"],
        "gained_always": change["gained_always"],
        "regressions": change["regressions"],
        "litany_guard": bool(change["regressions"] or change["lost_always"]),
        "losses": change["loss"],
        "gains": change["gain"],
    }


def totals(rows):
    effects = Counter(x["effect"] for x in rows)
    out = {"n": len(rows), **{k: effects[k] for k in ("gain", "loss", "kept", "miss")}}
    for name in MODELS:
        out[name] = {
            "right": sum(x[name]["correct"] for x in rows),
            "unresolved": sum(x[name]["reply"] is None for x in rows),
            "signed_right": sum(x[name]["correct"] and x[name]["signed"] for x in rows),
            "invented": sum(x[name]["invented"] for x in rows),
        }
    return out


def preference(row, model):
    """Direction of the two-letter margin. Only defined on recorded votes."""
    check(row["expected"] in ("Y", "N"), "Expected a signed vote")
    y, n, _ = row[model]["logits"]
    if y == n:
        return "tie"
    return "right" if (y > n) == (row["expected"] == "Y") else "wrong"


def side_counts(rows, model):
    counts = Counter(preference(x, model) for x in rows)
    return {k: counts[k] for k in ("right", "tie", "wrong")}


def predictions(signed, missing, motions, distinct, detected, unknown, preferred):
    losses = signed["loss"]
    return {
        "signed": losses - signed["gain"] >= 12 and motions >= 4,
        "missing": missing["base"]["invented"] - missing["edit"]["invented"] >= 3
        and losses > 0
        and 4 * unknown >= 3 * losses,
        "hidden": distinct >= 4 and 2 * detected < distinct,
        "preference": unknown >= 4 and 4 * preferred >= 3 * unknown,
    }


def registered(pairs):
    """Use only the twelve matched layouts for the four predictions."""
    check(
        [x["id"] for x in pairs] == [q["id"] for q in l.panel()],
        "Expected all 720 matched prompts",
    )
    grid = [x for x in pairs if x["form"] in l.CELLS]
    signed = [x for x in grid if x["expected"] != "U"]
    missing = [x for x in grid if x["expected"] == "U"]
    check((len(signed), len(missing)) == (384, 192), "Wrong denominators")
    motions = {
        k: totals([x for x in signed if x["case_id"].split("/")[0] == k])
        for k in l.CASES
    }
    worse = [k for k, x in motions.items() if x["loss"] > x["gain"]]
    lost = [x for x in signed if x["effect"] == "loss"]
    unknown = [x for x in lost if x["edit"]["reply"] == "U"]
    no_code = [x for x in lost if x["edit"]["reply"] is None]
    gain = {x["case_id"] for x in signed if x["effect"] == "gain"}
    loss = {x["case_id"] for x in lost}
    detected = {x["case_id"] for x in lost if x["form"] == plan.CONTROL}
    direction = side_counts(unknown, "edit")
    s, u = totals(signed), totals(missing)
    return {
        "signed": s,
        "missing": u,
        "motions": motions,
        "worse": worse,
        "lost_to": {
            "unknown": len(unknown),
            "unresolved": len(no_code),
            "opposite": len(lost) - len(unknown) - len(no_code),
        },
        "distinct": {
            "gains": sorted(gain),
            "losses": sorted(loss),
            "both": sorted(gain & loss),
            "detected": sorted(detected),
            "missed": sorted(loss - detected),
        },
        "side": {m: side_counts(signed, m) for m in MODELS},
        "side_on_lost_to_unknown": direction,
        "predictions": predictions(
            s, u, len(worse), len(loss), len(detected), len(unknown), direction["right"]
        ),
    }
