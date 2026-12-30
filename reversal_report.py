# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test whether answers reverse with the question and survive an option swap."""

import argparse
import json
from pathlib import Path

import explicit_owner
import name_report
import resolve_report as base
import resolve_study as runner
import reversal
import someone
from protocol import SYSTEM
from rerank import fingerprint, read
from rule_check import questions

PATTERNS = ("correct", "wrong", "yes", "no", "first", "second", "mixed", "invalid")
CHECKS = ("inverse", "order")
OUTCOMES = ("caught", "missed", "flagged", "kept", "invalid")


def load(host):
    return base.load(host, reversal)


def parse(row):
    text = name_report.reply(row)
    return text if text in ("YES", "NO") else None


def pattern(words, match):
    """Read this, another, this, another in YES-first then NO-first order."""
    if len(words) != 4 or not all(w in ("YES", "NO") for w in words):
        return "invalid"
    key = "YNYN" if match else "NYNY"
    code = "".join(w[0] for w in words)
    if code == key:
        return "correct"
    return {
        "YNYN": "wrong",
        "NYNY": "wrong",
        "YYYY": "yes",
        "NNNN": "no",
        "YYNN": "first",
        "NNYY": "second",
    }.get(code, "mixed")


def screen(first, second, key, method):
    """A flag requests review. A failed reply never counts as a correction."""
    if first is None:
        return "invalid"
    agree = second is not None and (
        first != second if method == "inverse" else first == second
    )
    if first == key:
        return "kept" if agree else "flagged"
    return "missed" if agree else "caught"


def buckets(names):
    return {k: [] for k in names}


def score(grid, topic=None):
    indices = base.indices(topic)
    if set(grid) != set(reversal.groups()) or any(
        len(v) != len(indices) for v in grid.values()
    ):
        raise ValueError("Provide four replies for each row, record and name.")
    cases = read(reversal.HERE / "cases.json")
    s = {k: buckets(PATTERNS) for k in ("all", "matches", "nonmatches")}
    for order in reversal.ORDERS:
        s[order] = buckets(("correct", "wrong", "yes", "no", "invalid"))
        for check in CHECKS:
            s[check + "_" + order] = buckets(OUTCOMES)
    s["flips"] = buckets(reversal.WORDS)
    s["incomplete"] = buckets(reversal.WORDS)
    s["pairs"] = buckets(
        ("changed_listed", "changed_alias", "untouched_listed", "untouched_alias")
    )
    s["complete"] = []
    for pos, i in enumerate(indices):
        case = f"reversal-{i + 1:02d}"
        perfect = True
        for side in reversal.SIDES:
            pair = case + "-" + side
            passed = {1: True, 2: True}
            for state in reversal.STATES:
                record = reversal.record(i, cases[i], state)
                for j, owner in enumerate(record["owners"], 1):
                    match = owner in record["people"]
                    if match:
                        target = j
                    tag = f"{pair}-{state}-{j}"
                    words = [
                        parse(
                            grid[reversal.column(i, state, side, f"{word}{j}{order}")][
                                pos
                            ]
                        )
                        for order in reversal.ORDERS
                        for word in reversal.WORDS
                    ]
                    kind = pattern(words, match)
                    s["all"][kind].append(tag)
                    s["matches" if match else "nonmatches"][kind].append(tag)
                    passed[j] &= kind == "correct"
                    expected = "YES" if match else "NO"
                    for n, order in enumerate(reversal.ORDERS):
                        first, other = words[2 * n : 2 * n + 2]
                        if None in (first, other):
                            outcome = "invalid"
                        elif first == other:
                            outcome = first.lower()
                        else:
                            outcome = "correct" if first == expected else "wrong"
                        s[order][outcome].append(tag)
                        for check, second in (
                            ("inverse", other),
                            ("order", words[2 - 2 * n]),
                        ):
                            s[check + "_" + order][
                                screen(first, second, expected, check)
                            ].append(tag)
                    for n, word in enumerate(reversal.WORDS):
                        a, b = words[n], words[n + 2]
                        if None in (a, b):
                            s["incomplete"][word].append(tag)
                        elif a != b:
                            s["flips"][word].append(tag)
            for j, ok in passed.items():
                if ok:
                    label = "changed" if j == target else "untouched"
                    s["pairs"][label + "_" + side].append(pair)
                else:
                    perfect = False
        if perfect:
            s["complete"].append(case)
    return s


def metrics(runs):
    result = {mode: score(runs[mode]) for mode in runner.MODES}
    result["differences"] = [
        f"reversal-{i:02d}-{col}"
        for col in runs["batch"]
        for i, (a, b) in enumerate(
            zip(runs["batch"][col], runs["single"][col], strict=True), 1
        )
        if a["ids"] != b["ids"]
    ]
    return result


def decision(hosts):
    runs = [hosts[h][m] for h in ("cpu", "gpu") for m in runner.MODES]
    shared = {
        p: sorted(set.intersection(*(set(r["all"][p]) for r in runs))) for p in PATTERNS
    }
    recommend = {}
    for method in CHECKS:
        results = [r[method + "_" + order] for r in runs for order in reversal.ORDERS]
        recommend[method] = all(z["caught"] and not z["flagged"] for z in results)
    return {
        "shared": shared,
        "yes_majority": len(shared["yes"]) > 96,
        "recommend": recommend,
    }


CONTROLS = (someone, explicit_owner)


def control_load(study):
    return base.load("gpu", study, cases=reversal.HERE / "cases.json")


def followup(original, extra, study):
    """Reuse the saved 'this person' calls. Change only the inverse question."""
    questions = study.groups()
    control = {"improved": True}
    for mode in runner.MODES:
        before = score(original[mode])
        after = score({**original[mode], **extra[mode]})
        diff = buckets(
            ("fixed_yn", "lost_yn", "fixed_ny", "lost_ny", "new_invalid", "lost_facts")
        )
        inverse = buckets(("matches", "nonmatches", "invalid"))
        for col, group in questions.items():
            order = col.split("-")[0][-2:]
            for i, (_, key) in enumerate(group):
                old = parse(original[mode][col][i])
                new = parse(extra[mode][col][i])
                qid = f"reversal-{i + 1:02d}-{col}"
                if new is None:
                    inverse["invalid"].append(qid)
                elif new == key:
                    inverse["matches" if key == "NO" else "nonmatches"].append(qid)
                if old != key and new == key:
                    diff["fixed_" + order].append(qid)
                if old == key and new != key:
                    diff["lost_" + order].append(qid)
                if old and not new:
                    diff["new_invalid"].append(qid)
        diff["lost_facts"] = sorted(
            set(before["all"]["correct"]) - set(after["all"]["correct"])
        )
        if (
            len(after["nonmatches"]["correct"]) <= len(before["nonmatches"]["correct"])
            or diff["lost_facts"]
            or diff["new_invalid"]
        ):
            control["improved"] = False
        control[mode] = {"changes": diff, "scores": after, "inverse": inverse}
    return control


def report():
    runs = {h: name_report.table(load(h)) for h in runner.HOSTS}
    results = {h: metrics(r) for h, r in runs.items()}
    return {
        **results,
        "decision": decision(results),
        **{
            study.HERE.name: followup(
                runs["gpu"], name_report.table(control_load(study)), study
            )
            for study in CONTROLS
        },
    }


def identity(topic):
    return {
        "protocol": reversal.FORMAT,
        "topic": topic,
        "digest": fingerprint([SYSTEM, questions(topic, study=reversal)]),
    }


def outcomes(folder):
    """Validate the scope and the partition of facts in a saved personal run."""
    data = read(folder / "scores.json")
    if not isinstance(data, dict) or not isinstance(data.get("study"), dict):
        raise TypeError("Choose a scored reversal_check.py directory.")
    scope = data["study"]
    topic = scope.get("topic")
    indices = base.indices(topic)
    if scope != identity(topic):
        raise ValueError("The study or questions changed.")
    groups = data.get("all")
    if not isinstance(groups, dict) or set(groups) != set(PATTERNS):
        raise ValueError("Missing answer categories.")
    expected = {
        f"reversal-{i + 1:02d}-{side}-{state}-{j}"
        for i in indices
        for side in reversal.SIDES
        for state in reversal.STATES
        for j in (1, 2)
    }
    result = {}
    for kind, items in groups.items():
        if not isinstance(items, list):
            raise TypeError("Expected a list of fact IDs.")
        for tag in items:
            if not isinstance(tag, str) or tag not in expected or tag in result:
                raise ValueError("Unexpected or duplicate fact ID.")
            result[tag] = kind
    if set(result) != expected:
        raise ValueError("Incomplete set of facts.")
    return result


def compare(before, after):
    a, b = outcomes(before), outcomes(after)
    if a.keys() != b.keys():
        raise ValueError("Compare the same topics in both runs.")
    changed = [tag for tag in sorted(a) if a[tag] != b[tag]]
    return {
        "facts": len(a),
        "before": sum(v == "correct" for v in a.values()),
        "after": sum(v == "correct" for v in b.values()),
        "gains": [tag for tag in changed if b[tag] == "correct"],
        "losses": [tag for tag in changed if a[tag] == "correct"],
        "changes": {tag: [a[tag], b[tag]] for tag in changed},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BEFORE", "AFTER"),
        help="Compare two scored reversal_check.py directories with the same questions.",
    )
    source.add_argument(
        "--run",
        type=Path,
        nargs="+",
        help="Compare one full run or both workers (listed, alias) with the release.",
    )
    a = p.parse_args()
    try:
        if a.compare:
            data = compare(*a.compare)
        elif a.run:
            data = base.compare(a.run, reversal, metrics)
        else:
            data = report()
        print(json.dumps(data, indent=2))
    except (TypeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc))
