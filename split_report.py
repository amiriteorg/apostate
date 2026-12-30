# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score one changing fact with one or two calls. Charge only the calls a method uses."""

import argparse
import json
from pathlib import Path

import change_report as paired
import change_study as change
import split_study as study
import verdict_report as base
from rerank import read
from split_study import ARMS, BLOCKS, HERE, HOSTS

METHODS = ("joint", "focus", "solo", "reuse")


def examples():
    cases = study.examples()
    for view in study.VIEWS:
        for arm in change.ARMS:
            for n, case in enumerate(cases, 1):
                key = paired.target(case, arm)
                item = f"split-{n:02}"
                yield {
                    "id": f"{item}-{view.lower()}-{arm}",
                    "case_id": item,
                    "view": view,
                    "state": arm,
                    "protocol": study.SCHEMA,
                    "system": change.SYSTEM,
                    "prompt": study.question(case, view, arm),
                    "expected": f"A {key[0]} B {key[1]}"
                    if view == "joint"
                    else key[int(view.endswith("B"))],
                }


def imported(path):
    return base.read_rows(path, list(examples()), len(study.examples()))


def audit(host, data, pieces):
    return base.audit_grid(
        data,
        pieces,
        study.identity(host),
        HERE,
        ARMS,
        study.MIXED,
        study.check_inputs,
        blocks=BLOCKS,
    )


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / f"{h}.json"), pieces) for h in HOSTS}


def word(reply):
    value = reply["text"].strip()
    if reply.get("status") or reply["limited"] or value not in ("YES", "NO"):
        return None
    return value


def routes(case):
    """Use first occurrences only for the simulated cache. The three live methods share no replies."""
    first = {}
    plan = {m: [] for m in METHODS}
    for arm in change.ARMS:
        plan["joint"].append(["joint-" + arm])
        for method in ("focus", "solo"):
            plan[method].append([f"{method}-{k}-{arm}" for k in "AB"])
        plan["reuse"].append(
            [
                first.setdefault(study.question(case, "solo-" + k, arm), name)
                for k, name in zip("AB", plan["solo"][-1], strict=True)
            ]
        )
    return plan


def judgment(row, names):
    if len(names) == 1:
        return paired.parse(row[names[0]])
    words = [word(row[name]) for name in names]
    return None if None in words else words


def normalized(values):
    """Use the earlier two-judgment scoring rule after validating both single answers."""
    return {"text": f"A {values[0]} B {values[1]}" if values else "", "limited": False}


def efficient(results, method):
    """Compare successes per token without division or rounding."""
    costs = results["costs"]
    if "input" not in costs["joint"]:
        return None
    hits = lambda m: len(results[m]["update"])
    size = lambda m: costs[m]["input"] + costs[m]["output"]
    return hits(method) * size("joint") >= hits("joint") * size(method)


def passes(results):
    """Primary decision is about two fresh isolated calls, never cached answers."""
    c = results["changes"]["solo"]
    return (
        results["misses"] == []
        and bool(c["update"]["gained"])
        and not any(c[k]["lost"] for k in ("update", "control"))
        and len(results["solo"]["complete"]) >= len(results["joint"]["complete"])
        and not any(c[k]["gained"] for k in ("invalid", "drift"))
        and efficient(results, "solo") is True
    )


def summarize(cases, rows, data=None):
    rows = [dict(zip(ARMS, r, strict=True)) for r in rows]
    predictions = {m: [] for m in METHODS}
    costs = {m: {"calls": 0} for m in METHODS}
    repeats = []
    lengths = None
    if data is not None:
        lengths = [
            {k: len(g[k][i]) for k in ARMS}
            for g in data["groups"]
            for i in range(len(g[ARMS[0]]))
        ]
        for cost in costs.values():
            cost.update(input=0, output=0)
    for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
        plan = routes(case)
        for method, paths in plan.items():
            predictions[method].append(
                [normalized(judgment(row, path)) for path in paths]
            )
            used = {name for path in paths for name in path}
            costs[method]["calls"] += len(used)
            if lengths is not None:
                costs[method]["input"] += sum(lengths[i][k] for k in used)
                costs[method]["output"] += sum(len(row[k]["ids"]) for k in used)
        for fresh, cached in zip(plan["solo"], plan["reuse"], strict=True):
            for x, y in zip(fresh, cached, strict=True):
                if row[x] != row[y]:
                    repeats.append([i + 1, x, y])
    scores = {m: paired.score(cases, predictions[m]) for m in METHODS}
    return {
        **scores,
        "costs": costs,
        "changes": {m: paired.compare(scores["joint"], scores[m]) for m in METHODS[1:]},
        "duplicates": repeats,
        "misses": base.check_repeats(data, ARMS, blocks=BLOCKS)
        if data is not None
        else None,
    }


def report(records=None):
    if records is None:
        records = load()
    hosts = {
        h: summarize(study.examples(), base.pairs(d, ARMS), d)
        for h, d in records.items()
    }
    return {"hosts": hosts, "passed": all(passes(hosts[h]) for h in ("cpu", "gpu"))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replies", type=Path)
    args = p.parse_args()
    result = (
        summarize(study.examples(), imported(args.replies))
        if args.replies
        else report()
    )
    print(json.dumps(result, indent=2))
