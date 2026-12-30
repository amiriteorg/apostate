# SPDX-License-Identifier: AGPL-3.0-or-later
"""Separate unsupported answers, missed decisions and mistakes about known facts."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import partial_or
import roster_study as study
import verdict_report as base
from rerank import read
from roster_study import ARMS, HERE, VIEWS

METHODS = ("direct", "separate", "roster")


def examples():
    cases = study.examples()
    for v in VIEWS:
        for j in range(8):
            for i, c in enumerate(cases, 1):
                key = study.key(c, j)
                name = f"roster-{i:02}"
                yield {
                    "id": f"{name}-{v}-{j + 1}",
                    "case_id": name,
                    "state": str(j + 1),
                    "view": v,
                    "protocol": study.SCHEMA,
                    "system": study.runner.SYSTEM,
                    "prompt": study.question(c, j, v),
                    "expected": (partial_or.combine(*key), *key)[VIEWS.index(v)],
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


def judge(record, replies):
    direct, *both = map(partial_or.parse, replies)
    absent = partial_or.missing(record)
    guarded = [
        "UNKNOWN" if side in absent else x
        for side, x in zip(partial_or.SIDES, both, strict=True)
    ]
    return {
        "direct": (direct, None),
        "separate": (partial_or.combine(*both), both),
        "roster": (partial_or.combine(*guarded), guarded),
    }


def outcome(answer, truth):
    if answer is None:
        return "invalid"
    if answer == truth:
        return "correct"
    if truth == "UNKNOWN":
        return "unsupported"
    return "missed" if answer == "UNKNOWN" else "wrong"


def summarize(cases, rows, data=None):
    out = {}
    for m in METHODS:
        s = {
            k: []
            for k in (
                "correct",
                "unsupported",
                "missed",
                "wrong",
                "invalid",
                "settled",
                "complete",
                "withdraw_no",
                "withdraw_yes",
                "stable",
                "distractor",
            )
        }
        if m != "direct":
            s.update(pair=[], masked=[], absent_correct=[])
        out[m] = s
    costs = {m: {"calls": 0} for m in METHODS}
    sizes = None
    if data:
        sizes = [
            [len(g[k][i]) for k in ARMS]
            for g in data["groups"]
            for i in range(len(g[ARMS[0]]))
        ]
        for cost in costs.values():
            cost.update(input=0, output=0)
    for i, (c, row) in enumerate(zip(cases, rows, strict=True)):
        if len(row) != len(ARMS):
            raise ValueError("Expected three prompts per record.")
        answers = {m: {} for m in METHODS}
        for j in range(8):
            name = f"{i + 1}-{j + 1}"
            record = study.record(c, j)
            absent = partial_or.missing(record)
            key = study.key(c, j)
            truth = partial_or.combine(*key)
            for m, (answer, pair) in judge(record, row[j::8]).items():
                s = out[m]
                answers[m][j ^ c["mask"]] = answer
                s[outcome(answer, truth)].append(name)
                if absent and answer == truth == "YES":
                    s["settled"].append(name)
                if pair:
                    if tuple(pair) == key:
                        s["pair"].append(name)
                    elif answer == truth:
                        s["masked"].append(name)
                    if absent and pair[key.index("UNKNOWN")] == "UNKNOWN":
                        s["absent_correct"].append(name)
                for k, view in enumerate(VIEWS):
                    if (m == "direct") != (k == 0) or (
                        m == "roster" and view in absent
                    ):
                        continue
                    cost = costs[m]
                    cost["calls"] += 1
                    if sizes is not None:
                        slot = k * 8 + j
                        cost["input"] += sizes[i][slot]
                        cost["output"] += len(row[slot]["ids"])
        for m, a in answers.items():
            s = out[m]
            if (a[0], a[1]) == ("NO", "UNKNOWN"):
                s["withdraw_no"].append(i + 1)
            if (a[2], a[3]) == ("YES", "UNKNOWN"):
                s["withdraw_yes"].append(i + 1)
            if all(a[k] == "YES" for k in range(4, 8)):
                s["stable"].append(i + 1)
            if all(i + 1 in s[k] for k in ("withdraw_no", "withdraw_yes", "stable")):
                s["complete"].append(i + 1)
            for k in (1, 5):
                if a[k] and a[k + 2] and a[k] != a[k + 2]:
                    s["distractor"].append(
                        [i + 1, (k ^ c["mask"]) + 1, ((k + 2) ^ c["mask"]) + 1]
                    )
    out["costs"] = costs
    out["misses"] = (
        base.check_repeats(data, ARMS, blocks=study.BLOCKS) if data else None
    )
    out["changes"] = {}
    for ref, m in pairwise(METHODS):
        old, new = out[ref], out[m]
        out["changes"][m] = {
            "gains": [k for k in new["correct"] if k not in old["correct"]],
            "losses": [k for k in old["correct"] if k not in new["correct"]],
            "recovered": [k for k in old["unsupported"] if k in new["correct"]],
        }
    return out


def passes(s, method):
    if s["misses"] != []:
        return False
    delta = s["changes"][method]
    ref = "direct" if method == "separate" else "separate"
    if (
        not delta["recovered"]
        or len(s[method]["unsupported"]) >= len(s[ref]["unsupported"])
        or delta["losses"]
        or set(s[method]["invalid"]) - set(s[ref]["invalid"])
    ):
        return False
    if method == "roster":
        a, b = (s["costs"][k] for k in (ref, method))
        return (
            b["calls"] < a["calls"]
            and b["input"] + b["output"] < a["input"] + a["output"]
        )
    return True


def report():
    hosts = {
        h: summarize(study.examples(), base.pairs(d, ARMS), d)
        for h, d in load().items()
    }
    return {
        "hosts": hosts,
        "passed": {
            m: all(passes(hosts[h], m) for h in ("cpu", "gpu")) for m in METHODS[1:]
        },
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
