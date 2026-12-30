# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare a direct verdict with two fresh replies about the rule and the entry."""

import argparse
import json
from pathlib import Path

import entry_study
import name_report
import partial_or
import resolve_report as base
import resolve_study as runner
import steps

METHODS = ("direct", "combined", "given_rule", "given_entry")
ERRORS = ("neither_wrong", "rule_wrong", "entry_wrong", "both_wrong")


def load(host):
    return base.load(host, steps)


def score(run, topic=None):
    """Keep the original question IDs so every change can be checked."""
    indices = base.indices(topic)
    if set(run) != set(steps.groups()) or any(
        len(col) != len(indices) for col in run.values()
    ):
        raise ValueError(
            "Provide all three prompts for each judgment in the selected topics."
        )
    stats = {k: [] for k in ("rule", "entry", "both", "both_topics", "masked", *ERRORS)}
    for method in METHODS:
        stats[method] = {
            k: []
            for k in (
                "correct",
                "invalid",
                "guesses",
                "listed",
                "alias",
                "match",
                "missing",
                "complete",
            )
        }
    for pos, i in enumerate(indices):
        count = 0
        for state in steps.STATES:
            for side in steps.SIDES:
                pair = f"{i + 1}-{side}-{state}"
                perfect = dict.fromkeys(METHODS, True)
                for v in steps.VERSIONS:
                    tag = f"{pair}-{v}"
                    rows = [
                        run[steps.column(i, state, v, side, p)][pos]
                        for p in steps.PROBES
                    ]
                    direct = partial_or.parse(rows[0])
                    rule, entry = map(name_report.reply, rows[1:])
                    claim = steps.choice(i)
                    combined = steps.decide(rule, entry, claim)
                    key, r, e = steps.answers(i, state, v)
                    if rule == r:
                        stats["rule"].append(tag)
                    if entry == e:
                        stats["entry"].append(tag)
                    if rule == r and entry == e:
                        stats["both"].append(tag)
                        count += 1
                    elif combined == key:
                        stats["masked"].append(tag)
                    if direct != key:
                        stats[ERRORS[(rule != r) + 2 * (entry != e)]].append(tag)
                    answers = (
                        direct,
                        combined,
                        steps.decide(r, entry, claim),
                        steps.decide(rule, e, claim),
                    )
                    for method, answer in zip(METHODS, answers, strict=True):
                        m = stats[method]
                        if answer == key:
                            m["correct"].append(tag)
                        else:
                            perfect[method] = False
                            if answer is None:
                                m["invalid"].append(tag)
                            elif key == "UNKNOWN":
                                m["guesses"].append(tag)
                for method, ok in perfect.items():
                    if ok:
                        stats[method][side if state == "other" else state].append(pair)
        if count == 12:
            stats["both_topics"].append(i + 1)
        for method in METHODS:
            m = stats[method]
            if sum(tag.startswith(f"{i + 1}-") for tag in m["correct"]) == 12:
                m["complete"].append(i + 1)
    direct, combined = stats["direct"], stats["combined"]
    for field, name, old, new in (
        ("correct", "gains", direct, combined),
        ("correct", "losses", combined, direct),
        ("invalid", "new_invalid", direct, combined),
        ("guesses", "new_guesses", direct, combined),
    ):
        before = set(old[field])
        stats[name] = [tag for tag in new[field] if tag not in before]
    return stats


def metrics(runs):
    result = {mode: score(runs[mode]) for mode in runner.MODES}
    result["differences"] = [
        f"steps-{i:02d}-{col}"
        for col in steps.groups()
        for i, (a, b) in enumerate(
            zip(runs["batch"][col], runs["single"][col], strict=True), 1
        )
        if a["ids"] != b["ids"]
    ]
    return result


def decision(hosts):
    common = set(range(1, steps.SIZE + 1))
    failures = []
    for h in ("cpu", "gpu"):
        for layout in runner.MODES:
            s = hosts[h][layout]
            common.intersection_update(
                set(s["both_topics"]) - set(s["direct"]["complete"])
            )
            for side in steps.SIDES:
                if len(s["combined"][side]) <= len(s["direct"][side]):
                    failures.append(f"{h} {layout} no improvement for {side}")
            for k in ("losses", "new_invalid", "new_guesses"):
                if s[k]:
                    failures.append(f"{h} {layout} {k}")
    if not common:
        failures.append("no shared complete repair")
    return {"recommend": not failures, "common": sorted(common), "failures": failures}


def claim_load():
    return base.load("gpu", entry_study, cases=steps.HERE / "cases.json")


def followup(original, extra):
    """Compare two retrieval prompts on the laptop, outside the main decision."""
    out = {}
    for mode, calls in extra.items():
        grid = original[mode]
        by_name = grid.copy()
        changes = {}
        for state in steps.STATES:
            stats = changes[state] = {
                k: []
                for k in (
                    "original",
                    "swap",
                    "name",
                    "changed",
                    "follows",
                    "opposite",
                    "both",
                    "gains",
                    "losses",
                    "invalid",
                )
            }
            for i in range(steps.SIZE):
                for v in steps.VERSIONS:
                    for side in steps.SIDES:
                        col = steps.column(i, state, v, side, "entry")
                        prefix = col.removesuffix("entry")
                        tag = f"{i + 1}-{side}-{state}-{v}"
                        before = name_report.reply(grid[col][i])
                        after = name_report.reply(calls[prefix + "swap"][i])
                        by_name[col] = calls[prefix + "name"]
                        bare = name_report.reply(by_name[col][i])
                        key = steps.answers(i, state, v)[2]
                        for test, answer in zip(
                            ("original", "swap", "name"),
                            (before, after, bare),
                            strict=True,
                        ):
                            if answer == key:
                                stats[test].append(tag)
                            if answer not in ("A", "B", "NONE"):
                                stats["invalid"].append(tag + "-" + test)
                        if before == after == key:
                            stats["both"].append(tag)
                        if before != after:
                            stats["changed"].append(tag)
                            if {before, after} == {"A", "B"}:
                                stats[
                                    "follows"
                                    if before == steps.choice(i)
                                    else "opposite"
                                ].append(tag)
                        if (before == key) != (bare == key):
                            stats["gains" if bare == key else "losses"].append(tag)
        scores = score(by_name)
        out[mode] = {
            "entries": changes,
            "verdict": scores["combined"],
            **{k: scores[k] for k in ("gains", "losses", "new_guesses", "new_invalid")},
        }
    return out


def report():
    runs = {h: name_report.table(load(h)) for h in runner.HOSTS}
    results = {h: metrics(v) for h, v in runs.items()}
    return {
        **results,
        "decision": decision(results),
        "claim": followup(runs["gpu"], name_report.table(claim_load())),
    }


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
        print(
            json.dumps(
                base.compare(a.run, steps, metrics) if a.run else report(), indent=2
            )
        )
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
