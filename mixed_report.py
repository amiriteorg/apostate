# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare every requested response and cutoff with the two-pass reference."""

import json
import math

import alone
import focused
import mixed
import mixed_study as study
import preserve
from opposite_reader import render
from rerank import read

HERE = study.HERE
SIDES = ("original", "edited")
SHORTCUTS = ("native", "mask")


def load():
    return {host: read(HERE / (host + ".json")) for host in study.HOSTS}


def rows(data, n=12):
    if set(data) != {"replies", "limited"}:
        raise ValueError("Unexpected response fields.")
    focused.validate(data, n)
    return [(v, i in data["limited"]) for i, v in enumerate(data["replies"], 1)]


def previous(host):
    early = read(preserve.HERE / (host + ".json"))["arms"]
    letters = read(alone.HERE / (host + ".json"))["arms"]
    prior = {}
    for side, k, m in (
        ("original", "original", "original"),
        ("edited", "preserve", "adapter"),
    ):
        qs = rows(letters[m]["batch"], 60)
        prior[side] = [
            rows(early[k]["known"], 12 if k == "original" else 120)[:12],
            qs[12:24],
            qs[48:60],
            rows(early[k]["cards"], 36)[:12],
        ]
    return prior


def audit(host, data):
    expected = study.expected(host)
    extra = {"runs", "before", "after", "peft"} | ({"gpu"} if host == "gpu" else set())
    if (
        {k: v for k, v in data.items() if k not in extra} != expected
        or not extra.issubset(data)
        or not isinstance(data["peft"], str)
        or not data["peft"]
        or (host == "gpu" and not data["gpu"])
    ):
        raise ValueError("The study inputs or runtime differ.")
    prior = previous(host)
    c = data["before"]
    if data["after"] != c or set(c) != {
        "original",
        "edited",
        "original_mask",
        "edited_mask",
    }:
        raise ValueError("Reload or removal did not reproduce both controls.")
    for key in SIDES:
        if c[key] != c[key + "_mask"] or rows(c[key]) != prior[key][3]:
            raise ValueError("The mask did not reproduce the card controls.")
    if len(data["runs"]) != 12:
        raise ValueError("Expected two complementary plans in each of six batches.")
    usec = dict.fromkeys(study.METHODS, 0)
    different = []
    misses = {m: {side: [] for side in SIDES} for m in SHORTCUTS}
    for idx, run in enumerate(data["runs"]):
        j, b = divmod(idx, 2)
        original, order = study.plan(j, b == 1)
        if (
            run["batch"] != j + 1
            or run["plan"] != "AB"[b]
            or run["original"] != original
            or any(type(v) is not bool for v in run["original"])
            or run["order"] != order
            or set(run["answers"]) != set(order)
            or set(run["seconds"]) != set(order)
        ):
            raise ValueError("Different plan, batch or timing order.")
        for k, t in run["seconds"].items():
            if (
                type(t) not in (int, float)
                or not math.isfinite(t)
                or t <= 0
                or t != round(t, 6)
            ):
                raise ValueError("Invalid elapsed time.")
            usec[k] += round(t * 1_000_000)
        results = run["answers"]
        ref = results["reference"]
        if set(ref) != set(SIDES) or (
            b and ref != data["runs"][idx - 1]["answers"]["reference"]
        ):
            raise ValueError("The two full passes did not repeat.")
        for s in SIDES:
            values = rows(ref[s])
            if j < 4 and values != prior[s][j]:
                raise ValueError(
                    f"{host} {s} batch {j + 1} did not reproduce earlier replies."
                )
        if not b:
            different.extend(
                j * 12 + i
                for i, (x, y) in enumerate(
                    zip(rows(ref["original"]), rows(ref["edited"])), 1
                )
                if x != y
            )
        target = rows(mixed.choose(ref["original"], ref["edited"], original))
        for m in SHORTCUTS:
            candidate = rows(results[m])
            for i, (a, v) in enumerate(zip(target, candidate)):
                if a != v:
                    misses[m]["original" if original[i] else "edited"].append(
                        j * 12 + i + 1
                    )
    for result in misses.values():
        for ids in result.values():
            ids.sort()
    return {
        "different": different,
        "misses": misses,
        "seconds": {k: t / 1_000_000 for k, t in usec.items()},
    }


def report(records=None):
    if records is None:
        records = load()
    if set(records) != set(study.HOSTS):
        raise ValueError("Need both Ryzen and the laptop.")
    hosts = {host: audit(host, records[host]) for host in study.HOSTS}
    eligible = [
        m
        for m in SHORTCUTS
        if all(
            not any(s["misses"][m].values())
            and s["seconds"][m] < s["seconds"]["reference"]
            for s in hosts.values()
        )
    ]
    return {
        "hosts": hosts,
        "eligible": eligible,
        "choice": next(iter(eligible), "reference"),
    }


def page():
    data = load()
    result = report(data)
    if result["choice"] != "mask":
        raise ValueError("The mask did not pass the published decision rule.")
    hosts = {}
    for host, record in data.items():
        answers = [{} for _ in range(72)]
        for run in record["runs"]:
            a = run["answers"]
            for j, keep in enumerate(run["original"]):
                key = "original" if keep else "edited"
                expected = rows(a["reference"][key])[j]
                row = {"reference": expected}
                for method in SHORTCUTS:
                    candidate = rows(a[method])[j]
                    if candidate != expected:
                        row[method] = candidate
                answers[(run["batch"] - 1) * 12 + j][key] = row
        hosts[host] = {**result["hosts"][host], "answers": answers}
    payload = {
        "hosts": hosts,
        "questions": [q for group in study.questions() for q in group],
        "base": study.BASE,
        "limits": study.LIMITS,
    }
    return render("mixed.html.in", payload)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
