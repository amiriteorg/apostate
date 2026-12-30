# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check both orders of an 'or' claim and both of its parts."""

import argparse
import json
from pathlib import Path

import change_report as paired
import clauses_study as study
from clauses_study import ARMS, HERE, VIEWS
from rerank import read
from split_report import word
from verdict_report import read_rows


def keys(c, n):
    lo, hi = c["limits"]
    return [
        "YES" if yes else "NO"
        for yes in (n < lo or n > hi, n < lo or n > hi, n < lo, n > hi)
    ]


def examples():
    cases = study.examples()
    for j, view in enumerate(VIEWS):
        for k in range(4):
            for i, c in enumerate(cases, 1):
                n = c["values"][k]
                case = f"clauses-{i:02}"
                yield {
                    "id": f"{case}-{view}-{k + 1}",
                    "case_id": case,
                    "view": view,
                    "state": str(k + 1),
                    "protocol": study.SCHEMA,
                    "system": study.base.SYSTEM,
                    "prompt": study.question(c, n, study.claims(c)[j]),
                    "expected": keys(c, n)[j],
                }


def imported(path):
    return read_rows(path, list(examples()), len(study.examples()))


def pairs(data, side="original"):
    return paired.pairs(data, side, arms=ARMS)


def combine(a, b):
    if a is None or b is None:
        return None
    return "YES" if "YES" in (a, b) else "NO"


def score(cases, rows):
    """IDs refer to claim, value position and, for individual answers, wording."""
    out = {
        k: []
        for k in (
            *VIEWS,
            "both",
            "complete",
            "flip",
            "invalid",
            "parts",
            "joined",
            "masked",
            "missed",
            "first_only",
            "second_only",
            "unscored",
        )
    }
    for i, (case, row) in enumerate(zip(cases, rows, strict=True), 1):
        if len(row) != len(ARMS):
            raise ValueError("Expected four questions per value.")
        good = 0
        for k, n in enumerate(case["values"]):
            name = f"{i}-{k + 1}"
            key = keys(case, n)
            got = [word(r) for r in row[k::4]]
            for v, w, t in zip(VIEWS, got, key, strict=True):
                if w is None:
                    out["invalid"].append(name + "-" + v)
                elif w == t:
                    out[v].append(name)
            a, b, x, y = got
            if got[:2] == key[:2]:
                out["both"].append(name)
                good += 1
            elif None in (a, b):
                out["unscored"].append(name)
            elif a != b:
                out["flip"].append(name)
                if key[0] == "YES":
                    first = a if key[2] == "YES" else b
                    out["first_only" if first == "YES" else "second_only"].append(name)
            if got[2:] == key[2:]:
                out["parts"].append(name)
                if got[:2] != key[:2]:
                    out["missed"].append(name)
            elif combine(x, y) == key[0]:
                out["masked"].append(name)
            if combine(x, y) == key[0]:
                out["joined"].append(name)
        if good == 4:
            out["complete"].append(i)
    return out


def compare(a, b):
    return {
        k: {
            "gained": [x for x in b[k] if x not in a[k]],
            "lost": [x for x in a[k] if x not in b[k]],
        }
        for k in (*VIEWS, "both", "complete", "flip", "invalid", "joined", "parts")
    }


def costs(data, side):
    totals = {k: {"calls": 0, "input": 0, "output": 0} for k in (*VIEWS[:2], "joined")}
    calls = iter(data["runs"][side])
    for group in data["groups"]:
        if "control" in group:
            continue
        for arm in ARMS:
            view = arm.rsplit("-", 1)[0]
            bucket = totals[view if view in VIEWS[:2] else "joined"]
            ids = group[arm]
            rows = next(calls)["rows"]
            bucket["calls"] += len(rows)
            bucket["input"] += sum(map(len, ids))
            bucket["output"] += sum(len(r["ids"]) for r in rows)
    return totals


def summarize(cases, rows, data=None, second=None):
    out = {"original": score(cases, rows), "misses": None}
    if data is not None:
        out["misses"] = paired.replay_misses(data)
        out["costs"] = {"original": costs(data, "original")}
        if "edited" in data["runs"]:
            second = pairs(data, "edited")
            out["costs"]["edited"] = costs(data, "edited")
            if "control" in data:
                out["witness"] = [
                    data["runs"][k][-1]["rows"][8] for k in ("original", "edited")
                ]
    if second is not None:
        out["edited"] = score(cases, second)
        out["changes"] = compare(out["original"], out["edited"])
    return out


def passes(host):
    a, b = host["original"], host["edited"]
    changes = host["changes"]
    control = host["witness"]
    return (
        not host["misses"]
        and all(not r["limited"] for r in control)
        and [r["text"].strip() for r in control] == ["TRUE", "FALSE"]
        and len(b["flip"]) < len(a["flip"])
        and all(len(b[k]) > len(a[k]) for k in ("both", "complete"))
        and not any(changes[k]["lost"] for k in (*VIEWS, "joined"))
        and not any(changes[k]["gained"] for k in ("flip", "invalid"))
    )


def audit(h, data, pieces):
    meta = study.identity(h)
    if {k: v for k, v in data.items() if k not in ("groups", "runs")} != meta:
        raise ValueError("Study or runtime changed.")
    pins = read(HERE / "inputs.json")["small" if h == "small" else "4b"]
    if [study.base.pins(g) for g in data["groups"]] != pins or set(data["runs"]) != set(
        study.base.phases(h != "small")
    ):
        raise ValueError("Changed inputs or phases.")
    return paired.check_calls(data, meta, pieces, ARMS)


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / f"{h}.json"), pieces) for h in study.HOSTS}


def report(records=None):
    if records is None:
        records = load()
    hosts = {
        h: summarize(study.examples(), pairs(data), data) for h, data in records.items()
    }
    return {"hosts": hosts, "passed": all(passes(hosts[h]) for h in ("cpu", "gpu"))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replies", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            summarize(study.examples(), imported(args.replies))
            if args.replies
            else report(),
            indent=2,
        )
    )
