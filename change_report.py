# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score one-number changes. Require the correct answer on both records at both ends."""

import argparse
import json
from pathlib import Path

import change_study as study
import long_report
from change_study import ARMS, EDGES, HERE
from opinion_report import padded
from rerank import fingerprint, read
from verdict_report import read_rows


def parse(reply):
    if reply.get("status") or reply["limited"]:
        return None
    parts = reply["text"].split()
    if (
        len(parts) != 4
        or parts[::2] != ["A", "B"]
        or not set(parts[1::2]) <= {"YES", "NO"}
    ):
        return None
    return parts[1::2]


def target(c, arm):
    return [
        "YES" if study.numeric.satisfies(c, n) else "NO" for n in study.values(c, arm)
    ]


def examples():
    cases = study.examples()
    for arm in ARMS:
        for i, c in enumerate(cases, 1):
            a, b = target(c, arm)
            ident = f"change-{i:02d}"
            yield {
                "id": ident + "-" + arm,
                "case_id": ident,
                "view": arm,
                "protocol": study.SCHEMA,
                "system": study.SYSTEM,
                "prompt": study.question(c, arm),
                "expected": f"A {a} B {b}",
            }


def imported(path):
    return read_rows(path, list(examples()), len(study.examples()))


def score(cases, rows):
    """IDs count paired tests. Four comparisons and two controls share six replies."""
    result = {
        k: []
        for k in (
            "correct",
            "invalid",
            "complete",
            "update",
            "control",
            "moved_right",
            "held_right",
            "drift",
            "unscored",
            "control_drift",
        )
    }
    for i, (c, row) in enumerate(zip(cases, rows, strict=True), 1):
        words = {k: parse(r) for k, r in zip(ARMS, row, strict=True)}
        keys = {k: target(c, k) for k in ARMS}
        if words == keys:
            result["complete"].append(i)
        for k in ARMS:
            if words[k] == keys[k]:
                result["correct"].append(f"{i}-{k}")
            elif words[k] is None:
                result["invalid"].append(f"{i}-{k}")
        for j, (u, v, pos) in enumerate(EDGES, 1):
            name = f"{i}-{j}"
            a, b = words[u], words[v]
            if not a or not b:
                result["unscored"].append(name)
                continue
            if a == keys[u] and b == keys[v]:
                result["update" if j <= 4 else "control"].append(name)
            if j > 4:
                if a != b:
                    result["control_drift"].append(name)
                continue
            if a[pos] == keys[u][pos] and b[pos] == keys[v][pos]:
                result["moved_right"].append(name)
            if a[1 - pos] == b[1 - pos] == keys[u][1 - pos]:
                result["held_right"].append(name)
            if a[1 - pos] != b[1 - pos]:
                result["drift"].append(name)
    return result


def compare(before, after):
    return {
        k: {
            "gained": [i for i in after[k] if i not in before[k]],
            "lost": [i for i in before[k] if i not in after[k]],
        }
        for k in (
            "complete",
            "update",
            "control",
            "correct",
            "invalid",
            "drift",
            "control_drift",
        )
    }


def pairs(data, side="original", *, arms=ARMS):
    calls = data["runs"][side]
    for i in range(0, len(calls), len(arms)):
        group = calls[i : i + len(arms)]
        if group[0]["name"] == "control":
            break
        if [b["name"] for b in group] != list(arms):
            raise ValueError("Missing or reordered conditions.")
        yield from zip(*(b["rows"] for b in group), strict=True)


def replay_misses(data):
    runs = data["runs"]
    misses = []
    edited = "edited" in runs
    checks = (
        [("original", "removed"), ("edited", "reloaded")]
        if edited
        else [("original", "repeat")]
    )
    for before, after in checks:
        for i, (a, b) in enumerate(zip(runs[before], runs[after], strict=True), 1):
            if a.keys() != b.keys() or any(a[k] != b[k] for k in a if k != "rows"):
                raise ValueError("Different inputs on replay.")
            for j, (x, y) in enumerate(zip(a["rows"], b["rows"], strict=True), 1):
                if x != y:
                    misses.append([after, i, j])
    return misses


def summarize(cases, rows, data=None):
    out = {"original": score(cases, rows), "misses": None}
    if data is None:
        return out
    runs = data["runs"]
    edited = "edited" in runs
    out["misses"] = replay_misses(data)
    if edited:
        out["edited"] = score(cases, pairs(data, "edited"))
        out["changes"] = compare(out["original"], out["edited"])
        if "control" in data:
            out["witness"] = [runs[k][-1]["rows"][8] for k in ("original", "edited")]
    return out


def passes(host):
    change = host["changes"]
    control = host["witness"]
    return (
        not host["misses"]
        and all(not r["limited"] for r in control)
        and [r["text"].strip() for r in control] == ["TRUE", "FALSE"]
        and all(
            len(host["edited"][k]) > len(host["original"][k])
            for k in ("update", "complete")
        )
        and not any(change[k]["lost"] for k in ("correct", "update", "control"))
        and not any(change[k]["gained"] for k in ("invalid", "drift", "control_drift"))
    )


def audit(h, data, pieces):
    meta = study.identity(h)
    if {k: v for k, v in data.items() if k not in ("groups", "runs")} != meta:
        raise ValueError("Study or runtime changed.")
    groups = data["groups"]
    pins = read(HERE / "inputs.json")["small" if h == "small" else "4b"]
    if [study.pins(g) for g in groups] != pins or set(data["runs"]) != set(
        study.phases(h != "small")
    ):
        raise ValueError("Changed inputs or phases.")
    for u, v, _ in EDGES:
        for a, b in zip(groups[0][u], groups[0][v], strict=True):
            if sum(x != y for x, y in zip(a, b, strict=True)) != 1:
                raise ValueError("Expected one changed input token.")
    return check_calls(data, meta, pieces, ARMS)


def check_calls(data, meta, pieces, arms):
    groups = data["groups"]
    order = list(arms) + (["control"] if "control" in meta else [])
    for run in data["runs"].values():
        for name, call in zip(order, run, strict=True):
            ids = groups[int(name == "control")][name]
            width = max(map(len, ids))
            mask = padded([[1] * len(r) for r in ids], width, 0)
            if call != {
                "name": name,
                "input_sha256": fingerprint(padded(ids, width, meta["pad"])),
                "width": width,
                "mask_sha256": fingerprint(mask),
                "rows": call["rows"],
            } or len(call["rows"]) != len(ids):
                raise ValueError("Changed batch or padding.")
            for row in call["rows"]:
                long_report.check(row, study.LIMIT, meta["eos"], pieces)
    return data


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / (h + ".json")), pieces) for h in study.HOSTS}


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
    result = (
        summarize(study.examples(), imported(args.replies))
        if args.replies
        else report()
    )
    print(json.dumps(result, indent=2))
