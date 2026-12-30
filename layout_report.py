# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare paired answers, retaining individual changes even at equal totals."""

import argparse
import json
from pathlib import Path

import cross
import cross_report
import layout
import name_report
import scope_report as base
from rerank import fingerprint, read

PASSES = ("original", "selected")


def items():
    for cell in layout.NEW:
        for col, batch in layout.groups(cell).items():
            for i, r in enumerate(batch, 1):
                if not r["edit"]:
                    continue
                tag = r["id"]
                yield {
                    "id": f"layout-{cell}-{tag}",
                    "case_id": "scope-" + tag.split("-")[1],
                    "request_id": tag,
                    "cell": cell,
                    "baseline": layout.baseline(cell),
                    "batch": col,
                    "row": i,
                    "protocol": layout.FORMAT,
                    "system": cross.scope.SYSTEM,
                    "prompt": r["prompt"],
                    "expected": r["expected"],
                }


def load(host, cell):
    if cell not in layout.NEW:
        return cross_report.load(host, cell)
    data = read(layout.HERE / f"{cell}-{host}.json")
    if data["settings"]["device"] != {"cpu": "cpu", "gpu": "cuda"}[host]:
        raise ValueError("Wrong device.")
    data["runs"] = name_report.table(data)
    del data["answers"]
    return data


def extract(cell, data):
    groups = layout.groups(cell)
    if cell not in layout.NEW:
        cross_report.measure(cell, data)
    else:
        pin = read(layout.HERE / "inputs.json")[cell]
        if (
            data["format"] != layout.FORMAT
            or data["cell"] != cell
            or data["system"] != cross.scope.SYSTEM
            or any(data[k] != v for k, v in pin.items())
            or list(data["runs"]) != list(cross.ARMS)
            or fingerprint(groups) != pin["questions"]
            or any(list(grid) != list(groups) for grid in data["runs"].values())
        ):
            raise ValueError("Changed inputs or passes.")
    return {
        arm: base.flatten(groups, {col: data["runs"][arm][col] for col in groups})
        for arm in cross.ARMS
    }


def measure(groups, runs):
    keys = {r["id"]: r["expected"] for g in groups.values() for r in g}
    names = {k for k in keys if k.startswith("name-")}
    checks = keys.keys() - names
    off = runs["original"]
    scores = {}
    for arm in PASSES:
        values = base.score(runs[arm], keys)
        del values["templates"]
        values["cutoffs"] = sorted(k for k in names if runs[arm][k]["limited"])
        scores[arm] = values
    return {
        "scores": scores,
        "unselected_changes": base.changed(off, runs["selected"], checks),
        "restored_changes": base.changed(off, runs["restored"], keys),
    }


def diff(a, b):
    return {"gained": sorted(set(b) - set(a)), "lost": sorted(set(a) - set(b))}


def analyze(host):
    cells = {}
    shifts = {}
    delta = {}
    values = {}
    for cell in layout.CELLS:
        groups = layout.groups(cell)
        runs = extract(cell, load(host, cell))
        values[cell] = runs
        cells[cell] = measure(groups, runs)
        if cell in layout.NEW:
            ref = layout.baseline(cell)
            keys = runs["original"].keys()
            names = {k for k in keys if k.startswith("name-")}
            shifts[cell] = base.changed(
                values[ref]["original"], runs["original"], keys - names
            )
            delta[cell] = {}
            for arm in PASSES:
                a = cells[ref]["scores"][arm]
                b = cells[cell]["scores"][arm]
                delta[cell][arm] = {
                    k: diff(a[k], b[k])
                    for k in ("complete", "correct", "invalid", "cutoffs")
                }
                delta[cell][arm]["changed"] = base.changed(
                    values[ref][arm], runs[arm], names
                )
    isolated = all(
        not v["unselected_changes"] and not v["restored_changes"]
        for v in cells.values()
    )
    return {
        "cells": cells,
        "baseline_control_changes": shifts,
        "changes": delta,
        "isolated": isolated,
    }


def decision(results):
    if not all(v["isolated"] for v in results.values()):
        return {"withheld": True}

    def passed(variant, word, arm):
        cell = f"{variant}-{word}"
        changes = [v["changes"][cell][arm]["complete"] for v in results.values()]
        return not any(x["lost"] for x in changes) and bool(
            set.intersection(*(set(x["gained"]) for x in changes))
        )

    def helps(variant, host):
        delta = results[host]["changes"][variant + "-local"]["original"]
        return len(delta["invalid"]["gained"]) < len(delta["invalid"]["lost"]) and len(
            delta["correct"]["gained"]
        ) > len(delta["correct"]["lost"])

    return {
        "perfect": all(
            len(v["cells"][kind + "-common"]["scores"]["selected"]["complete"]) == 24
            for kind in layout.SEPARATORS
            for v in results.values()
        ),
        "better": {
            arm: [
                k
                for k in ("space", "blank")
                if all(passed(k, w, arm) for w in layout.WORDS)
            ]
            for arm in PASSES
        },
        "camp": {k: all(helps(k, h) for h in results) for k in ("note", "removed")},
    }


def report():
    results = {h: analyze(h) for h in base.HOSTS}
    shared = {}
    for cell in layout.NEW:
        shared[cell] = {}
        for arm in PASSES:
            a, b = (results[h]["changes"][cell][arm]["correct"] for h in base.HOSTS)
            shared[cell][arm] = {
                k: sorted(set(a[k]) & set(b[k])) for k in ("gained", "lost")
            }
    return {**results, "shared": shared, "decision": decision(results)}


def brief(data):
    print("Complete questions, original / edited. Each requires all eight replies.")
    print(f"{'Input':<20} {'Total':>5} {'Ryzen':>9} {'Laptop':>9}")
    for cell in layout.CELLS:
        n = 24 if cell.split("-")[0] in layout.SEPARATORS else 4
        line = f"{cell:<20} {n:>5}"
        for h in base.HOSTS:
            scores = data[h]["cells"][cell]["scores"]
            count = " / ".join(str(len(scores[arm]["complete"])) for arm in PASSES)
            line += f" {count:>9}"
        print(line)
    print(
        "Local uses the writer’s question. Common uses the same question across records."
    )
    print(json.dumps(data["decision"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--brief", action="store_true")
    mode.add_argument(
        "--run", type=Path, help="Score one new combination from layout.py."
    )
    a = p.parse_args()
    if a.brief:
        brief(report())
    elif a.run:
        raw = read(a.run)
        print(
            json.dumps(
                measure(layout.groups(raw["cell"]), extract(raw["cell"], raw)), indent=2
            )
        )
    else:
        print(json.dumps(report(), indent=2))
