# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score changed and unchanged rules separately. Keep every gain and loss."""

import argparse
import json
from itertools import product
from pathlib import Path

import name_report
import pairs as study
from locate_report import HOSTS, binary
from protocol import SYSTEM
from rerank import fingerprint, read

CELLS = tuple(product("01", "01", study.ORDERS))


def case_id(records, i):
    return (
        f"pairs-{i + 1:02d}"
        if records is None
        else "own-" + fingerprint(records[i])[:16]
    )


class Sample:
    """Keep the original group number when replaying one question.

    Its parity controls the first pairing, query direction and reversed row.
    """

    def __init__(self, records=None, *, question=None):
        data = study.cases() if records is None else records
        self.cases = [
            (i, case_id(records, i), study.case(v)) for i, v in enumerate(data)
        ]
        self.questions = range(4)
        if question is not None:
            prefix, _, q = question.rpartition("-")
            self.cases = [row for row in self.cases if row[1] == prefix]
            if records is not None or not self.cases or q not in ("0", "1", "2", "3"):
                raise ValueError("Choose a published question such as pairs-01-1.")
            self.questions = [int(q)]
        self.groups = {}
        for i, _, names in self.cases:
            for k, row in study.prompts(names, i):
                if int(k.split("-")[1]) in self.questions:
                    self.groups.setdefault(k, []).append(row)

    def items(self):
        for col, group in self.groups.items():
            word, q, slot, reverse, order = col.split("-")
            for i, (prompt, key) in enumerate(group):
                case = self.cases[i][1]
                yield {
                    "id": case + "-" + col,
                    "case_id": case,
                    "question_id": case + "-" + q,
                    "wording": word,
                    "pairing": int(slot),
                    "reversed": bool(int(reverse)),
                    "order": order,
                    "protocol": study.FORMAT,
                    "system": SYSTEM,
                    "prompt": prompt,
                    "expected": key,
                }


def items(records=None):
    return Sample(records).items()


def outcome(left, right, *, change):
    """Both cells include a parsed answer and the expected answer."""
    (a, x), (b, y) = left, right
    if not a or not b:
        return "invalid"
    if a == x and b == y:
        return "both"
    if change:
        return "reversed" if a != b else a
    if a == b:
        return "wrong"
    return "lost" if a == x else "gained"


def tally(answers):
    """One block per name question. The three axes share the same eight replies."""
    counts = {
        "correct": [],
        "invalid": [],
        "yes": 0,
        "no": 0,
        "complete": [],
        "groups": [],
    }
    stable = ("both", "wrong", "lost", "gained", "invalid")
    for axis, keys in (
        ("swap", ("both", "reversed", "yes", "no", "invalid")),
        ("reverse", stable),
        ("order", stable),
    ):
        counts[axis] = {k: [] for k in keys}
    whole = {}
    for question, cells in answers.items():
        group = question.rsplit("-", 1)[0]
        perfect = True
        for coords, (v, key) in cells.items():
            tag = question + "-" + "-".join(coords)
            if v == key:
                counts["correct"].append(tag)
                counts[key] += 1
            else:
                perfect = False
                if v is None:
                    counts["invalid"].append(tag)
            for axis, kind in enumerate(("swap", "reverse", "order")):
                if coords[axis] != CELLS[0][axis]:
                    continue
                other = list(coords)
                other[axis] = CELLS[-1][axis]
                event = outcome((v, key), cells[tuple(other)], change=axis == 0)
                counts[kind][event].append(tag)
        if perfect:
            counts["complete"].append(question)
        whole[group] = whole.get(group, 0) + int(perfect)
    counts["groups"] = [g for g, v in whole.items() if v == 4]
    return counts


def changes(before, after):
    def gained(k):
        return sorted(set(after[k]) - set(before[k]))

    def lost(k):
        return sorted(set(before[k]) - set(after[k]))

    return {
        "gained": gained("complete"),
        "lost": lost("complete"),
        "groups_gained": gained("groups"),
        "groups_lost": lost("groups"),
        "fixed": gained("correct"),
        "broken": lost("correct"),
        "new_invalid": gained("invalid"),
    }


def score(grid, sample, *, folded=False):
    groups = sample.groups
    size = len(sample.cases)
    if (
        not size
        or set(groups) != set(grid)
        or any(len(v) != size for v in grid.values())
    ):
        raise ValueError("Incomplete or unexpected question groups.")
    out = {}
    for word in study.ASK:
        answers = {}
        for i, (_, group_id, _) in enumerate(sample.cases):
            for q in sample.questions:
                cells = {}
                for pos in CELLS:
                    col = f"{word}-{q}-" + "-".join(pos)
                    cells[pos] = binary(grid[col][i], folded), groups[col][i][1]
                answers[f"{group_id}-{q}"] = cells
        out[word] = tally(answers)
    delta = changes(out["person"], out["line"])
    passed = (
        bool(delta["gained"])
        and not (delta["lost"] or delta["new_invalid"])
        and len(delta["fixed"]) > len(delta["broken"])
    )
    return {**out, "changes": delta, "passed": passed if size == study.SIZE else None}


def controls(sample):
    """Read each prompt and then freeze the first pairing for each question."""
    groups = sample.groups
    out = {}
    for key in ("parser", "frozen"):
        result = {}
        for col, rows in groups.items():
            word, q, _slot, rev, order = col.split("-")
            src = rows if key == "parser" else groups[f"{word}-{q}-0-{rev}-{order}"]
            for i, (prompt, _) in enumerate(src):
                prefix = (word, i, q)
                correct = study.parse(prompt) == rows[i][1]
                result.setdefault(prefix, []).append(correct)
        out[key] = {
            w: {
                "correct": sum(sum(v) for k, v in result.items() if k[0] == w),
                "complete": sum(all(v) for k, v in result.items() if k[0] == w),
            }
            for w in study.ASK
        }
    return out


def analyze(grid, sample=None):
    sample = sample or Sample()
    return {
        "exact": score(grid, sample),
        "folded": score(grid, sample, folded=True),
        "controls": controls(sample),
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
        or set(raw["runs"]) != {"batch"}
        or fingerprint(read(study.HERE / f"{key}-inputs.json")) != raw["tokens"]
    ):
        raise ValueError("The study, model or prompts differ from the registration.")
    return analyze(raw["runs"]["batch"])


def load(host):
    data = read(study.HERE / (host + ".json"))
    if data["checkpoint"] != HOSTS[host] or data["host"] != (
        "small" if host == "smol" else host
    ):
        raise ValueError("Unexpected checkpoint or device.")
    runs = name_report.table(data)
    del data["answers"]
    return {**data, "runs": runs}


def decision(results):
    a, b = (results[h]["exact"] for h in ("cpu", "gpu"))
    shared = sorted(set(a["changes"]["gained"]) & set(b["changes"]["gained"]))
    ok = bool(shared) and a["passed"] and b["passed"]
    return {
        "shared": shared,
        "qwen": ok,
        "both": ok and results["smol"]["exact"]["passed"],
    }


def report():
    raw = {h: load(h) for h in HOSTS}
    results = {h: measure(v) for h, v in raw.items()}
    a, b = [raw[k]["runs"]["batch"] for k in ("cpu", "gpu")]
    hardware = sorted(
        f"{case_id(None, i)}-{k}"
        for k in a
        for i, (x, y) in enumerate(zip(a[k], b[k], strict=True))
        if x["ids"] != y["ids"]
    )
    return {**results, "decision": decision(results), "hardware": hardware}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="Score a registered pairs.py run.json.")
    a = p.parse_args()
    try:
        print(json.dumps(measure(read(a.run)) if a.run else report(), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))
