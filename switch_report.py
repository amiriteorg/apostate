# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare the five passes on matched questions, down to individual tokens."""

import argparse
import json
from pathlib import Path

import adapter
import name_report
import pairs_report
import switch as study
import switch_preview
from locate_report import binary
from protocol import SYSTEM
from rerank import fingerprint, read

HOSTS = ("cpu", "gpu")
OPTIONS = ("line", "random", "edit")


def case(i):
    return f"switch-{i + 1:02d}"


def items():
    for col, rows in study.groups().items():
        if not col.startswith(("person-", "line-")):
            continue
        word, q, a, b, order = col.split("-")
        for i, (prompt, key) in enumerate(rows):
            yield {
                "id": case(i) + "-" + col,
                "case_id": case(i),
                "question_id": case(i) + "-" + q,
                "wording": word,
                "pairing": int(a),
                "reversed": bool(int(b)),
                "order": order,
                "protocol": study.FORMAT,
                "system": SYSTEM,
                "prompt": prompt,
                "expected": key,
            }


def load(host):
    data = read(study.HERE / (host + ".json"))
    if host not in HOSTS or data["settings"]["device"] != (
        "cpu" if host == "cpu" else "cuda"
    ):
        raise ValueError("Unexpected device.")
    runs = name_report.table(data)
    del data["answers"]
    return {**data, "runs": runs}


def changed(before, after):
    return sorted(
        case(i) + "-" + col
        for col in before
        for i, (x, y) in enumerate(zip(before[col], after[col], strict=True))
        if x["ids"] != y["ids"]
    )


def score(rows, grid, arm):
    line = arm == "line"
    word = "line" if line else "person"
    expected = {k for k in rows if k.startswith("line-") == line}
    if set(grid) != expected or any(len(v) != 24 for v in grid.values()):
        raise ValueError("Missing or unexpected study answers.")
    answers = {}
    recovered = []
    checks = []
    for i in range(24):
        for q in range(4):
            cells = {}
            for pos in pairs_report.CELLS:
                col = f"{word}-{q}-" + "-".join(pos)
                value, key = binary(grid[col][i]), rows[col][i][1]
                cells[pos] = value, key
                if value is None and binary(grid[col][i], True) == key:
                    recovered.append(f"{case(i)}-{q}-" + "-".join(pos))
            answers[f"{case(i)}-{q}"] = cells
        for col in ("sum-yn", "sum-ny", "copy"):
            if not line and name_report.matches(grid[col][i], rows[col][i][1]):
                checks.append(case(i) + "-" + col)
    s = pairs_report.tally(answers)
    right = set(s["correct"]) | set(recovered)
    s["folded"] = {
        "recovered": recovered,
        "correct": len(right),
        "complete": sum(
            all(q + "-" + "-".join(pos) in right for pos in cells)
            for q, cells in answers.items()
        ),
    }
    for k in ("swap", "reverse", "order"):
        s[k] = len(s[k]["both"])
    if not line:
        s["checks"] = checks
    return s


def compare(scores, restoration):
    base = scores["original"]
    delta = {}
    passed = {}
    for arm in OPTIONS:
        target = scores[arm]
        d = pairs_report.changes(base, target)
        if arm != "line":
            d["checks_lost"] = sorted(set(base["checks"]) - set(target["checks"]))
            d["checks_gained"] = sorted(set(target["checks"]) - set(base["checks"]))
        delta[arm] = d
        passed[arm] = (
            bool(d["gained"])
            and not (d["lost"] or d["new_invalid"])
            and len(d["fixed"]) > len(d["broken"])
        )
    passed["edit"] = (
        passed["edit"]
        and not (restoration or delta["edit"]["checks_lost"])
        and all(
            len(scores["edit"]["complete"]) > len(scores[other]["complete"])
            for other in ("line", "random")
        )
    )
    return {
        "scores": scores,
        "changes": delta,
        "restoration": restoration,
        "passed": {k: passed[k] for k in ("edit", "line")},
    }


def measure(raw):
    rows = study.groups()
    pins = read(study.HERE / "inputs.json")
    if (
        raw["format"] != study.FORMAT
        or raw["system"] != SYSTEM
        or raw["model"] != pins["model"]
        or raw["edit"] != read(study.HERE / "fit.json")["sha256"]
        or raw["edit"] != adapter.digest(study.FILE)
        or any(raw[k] != v for k, v in pins["test"].items())
        or fingerprint(rows) != raw["questions"]
        or set(raw["runs"]) != set(study.ARMS)
    ):
        raise ValueError("Wrong questions, model or edit.")
    runs = raw["runs"]
    scores = {arm: score(rows, runs[arm], arm) for arm in study.ARMS}
    return compare(scores, changed(runs["original"], runs["restored"]))


def decision(results):
    out = {}
    for arm in ("edit", "line"):
        a, b = [set(results[h]["changes"][arm]["gained"]) for h in HOSTS]
        out[arm] = {
            "shared": sorted(a & b),
            "recommend": bool(a & b) and all(results[h]["passed"][arm] for h in HOSTS),
        }
    return out


def report():
    raw = {h: load(h) for h in HOSTS}
    results = {h: measure(v) for h, v in raw.items()}
    return {
        **results,
        "decision": decision(results),
        "preview": switch_preview.check(
            read(study.HERE / "preview.json"), raw["cpu"]["runs"]
        ),
        "hardware": {
            arm: changed(*(raw[h]["runs"][arm] for h in HOSTS)) for arm in study.ARMS
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="Score a switch.py test run.json.")
    a = p.parse_args()
    try:
        print(json.dumps(measure(read(a.run)) if a.run else report(), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))
