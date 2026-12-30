# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode the answer before checking whether a label swap changed the judgment."""

import argparse
import json
from pathlib import Path

import letters as study
import name_report
from protocol import SYSTEM
from rerank import fingerprint, read

HOSTS = {"gpu": "q4", "cpu": "q4", "smol": "smol"}
TASKS = ("rows", "sum", "word")
PAIRS = ("right", "wrong", "flips", "invalid")


def items():
    for col, group in study.groups().items():
        probe, code, order = col.split("-")
        for i, (prompt, key) in enumerate(group):
            case = f"letters-{i + 1:02d}"
            yield {
                "id": f"{case}-{col}",
                "case_id": case,
                "question_id": f"{case}-{probe}",
                "task": task(probe),
                "code": code,
                "order": order,
                "protocol": study.FORMAT,
                "system": SYSTEM,
                "prompt": prompt,
                "expected": key,
            }


def task(probe):
    return probe if probe in ("sum", "word") else "rows"


def decode(row, code, folded=False):
    """Keep cutoffs, provider failures and malformed answers out of the binary counts."""
    text = name_report.reply(row)
    if not text or not text.isascii():
        return None
    if folded:
        text = text.lower() if code == "plain" else text.upper()
    for meaning in ("yes", "no"):
        if text == study.label(meaning, code):
            return meaning
    return None


def pairs():
    return {k: [] for k in PAIRS}


def paired(a, b, key):
    if a is None or b is None:
        return "invalid"
    if a != b:
        return "flips"
    return "right" if a == key else "wrong"


def analyze(grid, codes, *, folded=False):
    """Within a mapping, compare orders. Within an order, compare mappings."""
    questions = study.questions()
    expected = {f"{p}-{c}-{o}" for p in questions for c in codes for o in study.ORDERS}
    if set(grid) != expected or any(len(v) != study.SIZE for v in grid.values()):
        raise ValueError("Missing or unexpected replies.")
    stats = {
        c: {
            **{k: [] for k in (*TASKS, "invalid", "complete", "second")},
            "order": pairs(),
        }
        for c in codes
    }
    mapping = pairs()
    for i in range(study.SIZE):
        case = f"letters-{i + 1:02d}"
        for probe, rows in questions.items():
            key = rows[i][1]
            qid = f"{case}-{probe}"
            answers = {}
            for c in codes:
                values = []
                for o in study.ORDERS:
                    text = decode(grid[f"{probe}-{c}-{o}"][i], c, folded)
                    values.append(text)
                    answers[c, o] = text
                    if task(probe) == "rows" and text == ("no" if o == "yn" else "yes"):
                        stats[c]["second"].append(f"{qid}-{o}")
                    if text == key:
                        stats[c][task(probe)].append(f"{qid}-{o}")
                    elif text is None:
                        stats[c]["invalid"].append(f"{qid}-{o}")
                if task(probe) == "rows":
                    stats[c]["order"][paired(*values, key)].append(qid)
            if task(probe) == "rows" and "a" in codes:
                for o in study.ORDERS:
                    mapping[paired(answers["a", o], answers["b", o], key)].append(
                        f"{qid}-{o}"
                    )
        for row in stats.values():
            if sum(t.startswith(case + "-") for t in row["rows"]) == 8:
                row["complete"].append(case)
    if "a" in codes:
        stats["mapping"] = mapping
        stats["both"] = sorted(
            set(stats["a"]["complete"]) & set(stats["b"]["complete"])
        )
    return stats


def compare(before, after):
    result = {}
    for k in ("complete", *TASKS):
        a, b = set(before[k]), set(after[k])
        result[k] = {"gained": sorted(b - a), "lost": sorted(a - b)}
    result["new_invalid"] = sorted(set(after["invalid"]) - set(before["invalid"]))
    result["pass"] = bool(result["complete"]["gained"]) and not (
        result["complete"]["lost"]
        or len(after["rows"]) < len(before["rows"])
        or result["new_invalid"]
        or result["sum"]["lost"]
        or result["word"]["lost"]
    )
    return result


def score(runs, *, folded=False):
    if set(runs) not in ({"original", "plain"}, set(study.ARMS)):
        raise ValueError("Expected the two prompt formats or all four research runs.")
    stats = {}
    for arm in ("original", "plain", "project"):
        if arm in runs:
            stats[arm] = analyze(
                runs[arm], ("plain",) if arm == "plain" else ("a", "b"), folded=folded
            )
    changes = {}
    for arm in ("plain", "project"):
        if arm in stats:
            changes[arm] = {
                c: compare(
                    stats["original"][c], stats[arm]["plain" if arm == "plain" else c]
                )
                for c in ("a", "b")
            }
    return {"scores": stats, "changes": changes}


def split(grid):
    return {
        arm: {k: grid[k] for k in study.columns(arm)} for arm in ("original", "plain")
    }


def measure(raw):
    key = raw["checkpoint"]
    pins = read(study.HERE / "inputs.json")
    if (
        key not in ("q4", "smol")
        or raw["system"] != SYSTEM
        or raw["format"] != study.FORMAT
        or raw["questions"] != pins["questions"]
        or raw["questions"] != fingerprint(study.groups())
        or any(raw[k] != v for k, v in pins[key].items())
    ):
        raise ValueError(
            "The study, model, input tokens or edit differs from the registration."
        )
    runs = raw["runs"]
    if set(runs) != set(study.ARMS):
        raise ValueError("Incomplete letter study.")
    inputs = read(study.HERE / f"{key}-inputs.json")
    if fingerprint(inputs) != raw["tokens"]:
        raise ValueError("Unexpected token IDs.")
    costs = {}
    for arm in study.ARMS:
        if set(runs[arm]) != set(study.columns(arm)):
            raise ValueError("Unexpected question groups.")
        costs[arm] = {}
        for c in ("plain",) if arm == "plain" else ("a", "b"):
            cols = [col for col in runs[arm] if col.split("-")[1] == c]
            sizes = [
                (len(prompt), len(reply["ids"]))
                for col in cols
                for prompt, reply in zip(inputs[col], runs[arm][col], strict=True)
            ]
            costs[arm][c] = {
                "calls": len(sizes),
                "input": sum(x for x, _ in sizes),
                "output": sum(y for _, y in sizes),
            }
    recovery = changed(runs["original"], runs["restored"])
    stats = score(runs)
    return {
        **stats,
        "folded": score(runs, folded=True)["scores"],
        "costs": costs,
        "recovery": recovery,
        "passed": {
            k: all(x["pass"] for x in v.values()) and (k == "plain" or not recovery)
            for k, v in stats["changes"].items()
        },
    }


def changed(a, b):
    if set(a) != set(b):
        raise ValueError("Mismatched columns.")
    return sorted(
        f"letters-{i + 1:02d}-{k}"
        for k in a
        for i, (x, y) in enumerate(zip(a[k], b[k], strict=True))
        if x["ids"] != y["ids"]
    )


def decision(results):
    decisions = {}
    for method in ("plain", "project"):
        shared = sorted(
            set.intersection(
                *(
                    set(results[h]["changes"][method][k]["complete"]["gained"])
                    for h in ("cpu", "gpu")
                    for k in ("a", "b")
                )
            )
        )
        passed = bool(shared) and all(
            results[h]["passed"][method] for h in ("gpu", "cpu")
        )
        decisions[method] = {
            "shared": shared,
            "qwen": passed,
            "both": passed and results["smol"]["passed"][method],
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
    return {
        **results,
        "decision": decision(results),
        "hardware": {
            arm: changed(raw["gpu"]["runs"][arm], raw["cpu"]["runs"][arm])
            for arm in study.ARMS
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="Score a registered letters.py run.json.")
    a = p.parse_args()
    try:
        print(json.dumps(measure(read(a.run)) if a.run else report(), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))
