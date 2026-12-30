# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score copies, comparisons and independent judgments. Keep every gain and loss."""

import argparse
import json
from pathlib import Path

import locate as study
import name_report
from protocol import SYSTEM
from rerank import fingerprint, read

HOSTS = {"gpu": "q4", "cpu": "q4", "smol": "smol"}
METHODS = (*study.VIEWS, "given", "chain", "rule")
TESTS = ("target", "chain", "rule")


def case_id(records, i):
    return (
        f"locate-{i + 1:02d}"
        if records is None
        else "own-" + fingerprint(records[i])[:16]
    )


def items(records=None):
    cases = study.cases() if records is None else records
    for col, group in study.groups(cases).items():
        task = col.split("-")[0]
        for i, (prompt, key) in enumerate(group):
            case = case_id(records, i)
            yield {
                "id": case + "-" + col,
                "case_id": case,
                "task": task,
                "probe": col,
                "protocol": study.FORMAT,
                "system": SYSTEM,
                "prompt": prompt,
                "expected": key,
            }


def binary(row, folded=False):
    v = name_report.reply(row)
    if folded and v and v.isascii():
        v = v.lower()
    return v if v in ("yes", "no") else None


def verdict(meaning, word):
    if meaning is None:
        return None
    return meaning if word == "this" else {"yes": "no", "no": "yes"}[meaning]


def apply_rule(copied, rows, aliases):
    """Use only the reported name, possible owners and an explicit equivalence."""
    if copied not in rows:
        return None
    return "yes" if copied in aliases else "no"


def deltas(before, after):
    a, b = map(set, (before["correct"], after["correct"]))
    u, v = map(set, (before["complete"], after["complete"]))
    return {
        "fixed": sorted(b - a),
        "broken": sorted(a - b),
        "gains": sorted(v - u),
        "losses": sorted(u - v),
        "new_invalid": sorted(set(after["invalid"]) - set(before["invalid"])),
    }


def score(grid, records=None, *, folded=False, inputs=None):
    cases = study.cases() if records is None else records
    groups = study.groups(cases)
    if (
        not cases
        or set(grid) != set(groups)
        or any(len(v) != len(cases) for v in grid.values())
    ):
        raise ValueError("Missing or unexpected question groups.")
    copies = {"correct": [], "other": [], "invalid": []}
    comparisons = {"correct": [], "wrong": [], "invalid": []}
    comparison_hits = {"yes": 0, "no": 0}
    stats = {
        m: {"correct": [], "invalid": [], "complete": [], "wrong_copy": []}
        for m in METHODS
    }
    paths = {
        k: {"all": [], "errors": [], "fixed": [], "broken": []}
        for k in ("both_right", "copy_failed", "comparison_failed", "both_failed")
    }
    used = {m: set() for m in METHODS}
    for i, record in enumerate(cases):
        case = case_id(records, i)
        aliases = (record["named"], record["alias"])
        lookups = {}
        for j in range(3):
            name = study.candidate(record, i, j)
            for order in study.ORDERS:
                col = f"same-{j}-{order}"
                v = binary(grid[col][i], folded)
                lookups[name, order] = (v, col)
                result = (
                    "invalid"
                    if not v
                    else "correct"
                    if v == groups[col][i][1]
                    else "wrong"
                )
                comparisons[result].append(case + "-" + col)
                if result == "correct":
                    comparison_hits[v] += 1
        for slot in (0, 1):
            rows = study.owners(record, i, slot)
            col = f"copy-{slot}"
            owner = rows[record["row"] - 1]
            copied = name_report.reply(grid[col][i])
            rule = apply_rule(copied, rows, aliases)
            copy_ok = copied == owner
            result = "correct" if copy_ok else "invalid" if rule is None else "other"
            copies[result].append(case + "-" + col)
            for m in ("chain", "rule"):
                used[m].add((col, i))
            for order in study.ORDERS:
                known, exact_col = lookups[owner, order]
                used["given"].add((exact_col, i))
                selected = None
                if rule is not None:
                    selected, selected_col = lookups[copied, order]
                    used["chain"].add((selected_col, i))
                same_ok = known == groups[exact_col][i][1]
                bucket = (
                    ("both_right" if same_ok else "comparison_failed")
                    if copy_ok
                    else ("copy_failed" if same_ok else "both_failed")
                )
                path = paths[bucket]
                for word in study.WORDS:
                    suffix = f"{slot}-{word}-{order}"
                    tag = case + "-" + suffix
                    key = groups["direct-" + suffix][i][1]
                    replies = {
                        "given": verdict(known, word),
                        "chain": verdict(selected, word),
                        "rule": verdict(rule, word),
                    }
                    for m in study.VIEWS:
                        probe = m + "-" + suffix
                        used[m].add((probe, i))
                        replies[m] = binary(grid[probe][i], folded)
                    for m, v in replies.items():
                        if v is None:
                            stats[m]["invalid"].append(tag)
                        if v == key:
                            stats[m]["correct"].append(tag)
                            if m in ("rule", "chain") and not copy_ok:
                                stats[m]["wrong_copy"].append(tag)
                    path["all"].append(tag)
                    if replies["direct"] != key:
                        path["errors"].append(tag)
                        if replies["target"] == key:
                            path["fixed"].append(tag)
                    elif replies["target"] != key:
                        path["broken"].append(tag)
        for s in stats.values():
            if sum(v.startswith(case + "-") for v in s["correct"]) == 8:
                s["complete"].append(case)
    changes = {k: deltas(stats["direct"], v) for k, v in stats.items() if k != "direct"}
    passed = {
        m: bool(changes[m]["gains"])
        and not (changes[m]["losses"] or changes[m]["new_invalid"])
        and len(changes[m]["fixed"]) > len(changes[m]["broken"])
        for m in TESTS
    }
    passed["target"] &= all(
        len(stats["target"][k]) > len(stats["other"][k])
        for k in ("complete", "correct")
    )
    costs = {k: {"calls": len(calls)} for k, calls in used.items()}
    for m, calls in used.items():
        if inputs is not None:
            costs[m]["input"] = sum(len(inputs[k][i]) for k, i in calls)
            costs[m]["output"] = sum(len(grid[k][i]["ids"]) for k, i in calls)
    return {
        "copies": copies,
        "comparisons": comparisons,
        "comparison_hits": comparison_hits,
        "methods": stats,
        "paths": paths,
        "changes": changes,
        "passed": passed,
        "costs": costs,
    }


def analyze(grid, records=None, inputs=None):
    return {
        "exact": score(grid, records, inputs=inputs),
        "folded": score(grid, records, folded=True, inputs=inputs),
    }


def measure(raw):
    model = raw["checkpoint"]
    pins = read(study.HERE / "inputs.json")
    if (
        model not in ("q4", "smol")
        or raw["system"] != SYSTEM
        or raw["format"] != study.FORMAT
        or raw["questions"] != pins["questions"]
        or raw["questions"] != fingerprint(study.groups())
        or any(raw[k] != v for k, v in pins[model].items())
        or set(raw["runs"]) != {"batch"}
    ):
        raise ValueError("The study, model or prompts differ from the registration.")
    inputs = read(study.HERE / f"{model}-inputs.json")
    if fingerprint(inputs) != raw["tokens"]:
        raise ValueError("Unexpected token IDs.")
    return analyze(raw["runs"]["batch"], inputs=inputs)


def decision(results):
    decisions = {}
    for m in TESTS:
        shared = sorted(
            set.intersection(
                *(
                    set(results[h]["exact"]["changes"][m]["gains"])
                    for h in ("cpu", "gpu")
                )
            )
        )
        passed = bool(shared) and all(
            results[h]["exact"]["passed"][m] for h in ("gpu", "cpu")
        )
        decisions[m] = {
            "shared": shared,
            "qwen": passed,
            "both": passed and results["smol"]["exact"]["passed"][m],
        }
    return decisions


def load(host):
    data = read(study.HERE / (host + ".json"))
    if data["checkpoint"] != HOSTS[host]:
        raise ValueError("Unexpected checkpoint.")
    runs = name_report.table(data)
    del data["answers"]
    return {**data, "runs": runs}


def report():
    raw = {h: load(h) for h in HOSTS}
    results = {h: measure(v) for h, v in raw.items()}
    a, b = [raw[k]["runs"]["batch"] for k in ("cpu", "gpu")]
    hardware = sorted(
        f"locate-{i + 1:02d}-{k}"
        for k in a
        for i, (x, y) in enumerate(zip(a[k], b[k], strict=True))
        if x["ids"] != y["ids"]
    )
    return {**results, "decision": decision(results), "hardware": hardware}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="Score a registered locate.py run.json.")
    a = p.parse_args()
    try:
        print(json.dumps(measure(read(a.run)) if a.run else report(), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))
