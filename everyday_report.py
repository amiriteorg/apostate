# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score final OR decisions separately from the evidence in each part."""

import argparse
import json
from pathlib import Path

import ask_or
import everyday_study as study
import verdict_report as base
from clauses_report import combine, word
from everyday_study import ARMS, HERE, VIEWS
from rerank import read

METHODS = (*VIEWS[:4], "separate")


def examples():
    cases = study.examples()
    for view in VIEWS:
        for j in range(4):
            for i, c in enumerate(cases):
                a, b = c["keys"][j]
                truth = combine(a, b)
                key = {
                    "direct": truth,
                    "reverse": truth,
                    "joint": a + " " + b,
                    "swapped": b + " " + a,
                    "left": a,
                    "right": b,
                }
                name = f"everyday-{i // 2 + 1:02}"
                yield {
                    "id": f"{name}-{c['form']}-{view}-{j + 1}",
                    "case_id": name,
                    "wording": c["form"],
                    "state": str(j + 1),
                    "view": view,
                    "protocol": study.SCHEMA,
                    "system": study.runner.SYSTEM,
                    "prompt": study.question(c, j, view),
                    "expected": key[view],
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
        blocks=study.BLOCKS,
    )


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / f"{h}.json"), pieces) for h in study.HOSTS}


def judgments(replies):
    """Report each pair in the original left/right order, including for the reversed question."""
    direct, reverse, joint, swapped, a, b = replies
    result = {"direct": (word(direct), None), "reverse": (word(reverse), None)}
    for method, pair in (
        ("joint", ask_or.pair(joint)),
        ("swapped", ask_or.pair(swapped)[::-1]),
        ("separate", (word(a), word(b))),
    ):
        result[method] = (combine(*pair), pair)
    return result


def compare(before, after):
    return {
        "gained": [x for x in after if x not in before],
        "lost": [x for x in before if x not in after],
    }


def costs(rows, data):
    sizes = None
    if data:
        sizes = [
            [len(g[k][i]) for k in ARMS]
            for g in data["groups"]
            for i in range(len(g[ARMS[0]]))
        ]
    result = {}
    for i, m in enumerate(METHODS):
        slots = range(4 * i, 4 * (i + 1) if i < 4 else 24)
        cost = {"calls": len(slots) * len(rows)}
        if sizes is not None:
            cost["input"] = sum(line[j] for line in sizes for j in slots)
            cost["output"] = sum(len(line[j]["ids"]) for line in rows for j in slots)
        result[m] = cost
    return result


def score(cases, rows):
    out = {m: {"correct": [], "complete": [], "invalid": []} for m in METHODS}
    for m in METHODS[2:]:
        out[m].update(parts=[], pair=[], masked=[])
    changes = {"direct": [], "joint": [], "parts": []}
    for i, (c, row) in enumerate(zip(cases, rows, strict=True)):
        if len(row) != len(ARMS):
            raise ValueError("Expected six prompts for each of four records.")
        name = f"{i // 2 + 1}-{c['form']}"
        solved = set(METHODS)
        for j, (a, b) in enumerate(c["keys"]):
            ident = f"{name}-{j + 1}"
            key = combine(a, b)
            answers = judgments(row[j::4])
            for m, (answer, pair) in answers.items():
                scores = out[m]
                if answer == key:
                    scores["correct"].append(ident)
                else:
                    solved.discard(m)
                    if answer is None:
                        scores["invalid"].append(ident)
                if pair:
                    for side, x, y in zip(("left", "right"), pair, (a, b), strict=True):
                        if x == y:
                            scores["parts"].append(f"{ident}-{side}")
                    if pair == (a, b):
                        scores["pair"].append(ident)
                    elif answer == key:
                        scores["masked"].append(ident)
            for x, y in (("direct", "reverse"), ("joint", "swapped")):
                (w, p), (v, q) = answers[x], answers[y]
                if w and v:
                    if w != v:
                        changes[x].append(ident)
                    if p != q:
                        changes["parts"].append(ident)
        for m in solved:
            out[m]["complete"].append(name)
    return {
        **out,
        "flips": changes,
        "vs_separate": {
            m: {
                k: compare(out["separate"][k], out[m][k])
                for k in ("correct", "invalid", "parts")
                if k in out[m]
            }
            for m in METHODS[:4]
        },
    }


def summarize(cases, rows, data=None):
    rows = list(rows)
    return {
        **score(cases, rows),
        "costs": costs(rows, data),
        "misses": base.check_repeats(data, ARMS, blocks=study.BLOCKS) if data else None,
    }


def cheaper(s, m):
    def total(k):
        c = s["costs"][k]
        return c["input"] + c["output"]

    return total(m) < total("separate")


def passes(s):
    if s["misses"] != []:
        return False
    for m in ("joint", "swapped"):
        delta = s["vs_separate"][m]
        if (
            not cheaper(s, m)
            or delta["correct"]["lost"]
            or delta["parts"]["lost"]
            or delta["invalid"]["gained"]
        ):
            return False
    return True


def transfers(s):
    return s["misses"] == [] and all(
        s["vs_separate"][m]["correct"]["lost"]
        and not s["vs_separate"][m]["correct"]["gained"]
        for m in ("direct", "reverse")
    )


def report(records=None):
    if records is None:
        records = load()
    hosts = {
        h: summarize(study.examples(), base.pairs(d, ARMS), d)
        for h, d in records.items()
    }
    return {
        "hosts": hosts,
        "passed": all(passes(hosts[h]) for h in ("cpu", "gpu")),
        "transfer": all(transfers(hosts[h]) for h in ("cpu", "gpu")),
    }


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
