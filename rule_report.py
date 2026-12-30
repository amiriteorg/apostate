# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure which verdicts follow a change in the rule and which should stay put."""

import argparse
import json
from pathlib import Path

import name_report
import partial_or
import resolve_report as base
import resolve_study as runner
import roster
import rules
from rerank import read

METHODS = {"original": ("one", "more"), "explicit": ("cannot", "can")}


def load(host):
    return base.load(host, rules)


def score(run, topic=None):
    """IDs always describe the same question across wordings."""
    indices = base.indices(topic)
    cols = {
        f"{v}-{side}-{j}"
        for v in rules.VERSIONS
        for side in rules.SIDES
        for j in (1, 2, 3)
    }
    if set(run) != cols or any(len(rows) != len(indices) for rows in run.values()):
        raise ValueError("Expected complete topics with both name forms and all rules.")
    result = {}
    for method, versions in METHODS.items():
        stats = result[method] = {
            k: []
            for k in (
                "correct",
                "invalid",
                "guesses",
                "false_no",
                "listed",
                "alias",
                "match",
                "missing",
                "complete",
                "contradictions",
                "pairs",
            )
        }
        for pos, i in enumerate(indices):
            complete = True
            for state in rules.STATES:
                for side in rules.SIDES:
                    pair = f"{i + 1}-{side}-{state}"
                    both = True
                    for v, limit in zip(versions, ("one", "many"), strict=True):
                        key = rules.expected(v, state)
                        val = partial_or.parse(
                            run[rules.column(i, state, v, side)][pos]
                        )
                        tag = f"{pair}-{limit}"
                        if val == key:
                            stats["correct"].append(tag)
                            if key == "NO":
                                stats["contradictions"].append(tag)
                        else:
                            both = complete = False
                            if val is None:
                                stats["invalid"].append(tag)
                            elif key == "UNKNOWN":
                                stats["guesses"].append(tag)
                                if val == "NO" and limit == "many":
                                    stats["false_no"].append(tag)
                    if both:
                        stats["pairs"].append(pair)
                        stats[side if state == "other" else state].append(pair)
            if complete:
                stats["complete"].append(i + 1)
    original, explicit = (result[k] for k in METHODS)

    def added(field, old=original, new=explicit):
        previous = set(old[field])
        return [i for i in new[field] if i not in previous]

    result.update(
        gains=added("correct"),
        losses=added("correct", explicit, original),
        new_guesses=added("guesses"),
        new_invalid=added("invalid"),
        pair_gains=added("pairs"),
        pair_losses=added("pairs", explicit, original),
    )
    return result


def metrics(runs):
    results = {m: score(runs[m]) for m in runner.MODES}
    results["differences"] = [
        f"{col}-{i}"
        for col in rules.groups()
        for i, (a, b) in enumerate(
            zip(runs["batch"][col], runs["single"][col], strict=True), 1
        )
        if a["ids"] != b["ids"]
    ]
    return results


def decision(stats):
    failures = []
    common = None
    for host in ("cpu", "gpu"):
        for mode in runner.MODES:
            result = stats[host][mode]
            old, new = result["original"], result["explicit"]
            gains = set(new["alias"]) - set(old["alias"])
            common = gains if common is None else common & gains
            reasons = [
                f"no improvement for {k}"
                for k in rules.SIDES
                if len(new[k]) <= len(old[k])
            ]
            if not new["complete"]:
                reasons.append("no complete topic")
            reasons.extend(
                k for k in ("losses", "new_guesses", "new_invalid") if result[k]
            )
            failures.extend(f"{host} {mode} {reason}" for reason in reasons)
    if not common:
        failures.append("no common alias repair")
    return {"recommend": not failures, "common": sorted(common), "failures": failures}


def reference():
    """Post hoc controls use the structured entries and aliases, without model replies."""
    counts = {}
    for label, ignore in (("ignore", True), ("exact", False)):
        grid = {k: [] for k in rules.groups()}
        for i, state, v, row in rules.records():
            if ignore:
                row["exclusive"] = False
            answers = roster.exact(row)
            for side, field in zip(rules.SIDES, partial_or.SIDES, strict=True):
                grid[rules.column(i, state, v, side)].append(
                    {"text": answers[field], "limited": False}
                )
        stats = score(grid)
        if stats["original"] != stats["explicit"]:
            raise ValueError("Reference answers changed with the phrasing.")
        counts[label] = {k: len(v) for k, v in stats["original"].items()}
    return counts


def report():
    results = {h: metrics(name_report.table(load(h))) for h in runner.HOSTS}
    return {**results, "decision": decision(results), "reference": reference()}


def replay(raw):
    host = raw.get("host")
    if host not in runner.HOSTS or set(raw.get("runs", ())) != set(runner.MODES):
        raise ValueError("Use a full registered rules run.")
    expected = name_report.table(load(host))
    checked = base.load(host, rules, data=base.compact(raw))
    runs = name_report.table(checked)
    changed = {
        m: [
            f"rules-{i:02d}-{col}"
            for col in expected[m]
            for i, (before, after) in enumerate(
                zip(expected[m][col], runs[m][col], strict=True), 1
            )
            if before != after
        ]
        for m in runner.MODES
    }
    return {
        "identical": not any(changed.values()),
        "changed": changed,
        "scores": metrics(runs),
    }


def compare(paths):
    if len(paths) == 1:
        return replay(read(paths[0]))
    if len(paths) == 2:
        return replay(runner.combine(read(paths[0]), read(paths[1]), study=rules))
    raise ValueError("Provide one complete run or the listed and alias runs in order.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        type=Path,
        nargs="+",
        help="Compare a full run.json or the listed and alias files with the archive.",
    )
    a = p.parse_args()
    try:
        print(json.dumps(compare(a.run) if a.run else report(), indent=2))
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
