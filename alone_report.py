# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the single-user study and the separate masked padding test."""

import json
import math

import alone
import alone_study as study
import preserve
from opposite_reader import render
from rerank import fingerprint, read

HERE = study.HERE
METHODS = ("original", "instruction", "adapter")
WORDS = ("globe", "brush", "plant", "crane", "spice", "train")


def load(host):
    return tuple(read(HERE / (host + tag + ".json")) for tag in ("", "-pad"))


def replay(host, arms):
    for mode, suffix in (("alone", "-single"), ("batch", "")):
        old = read(preserve.HERE / (host + suffix + ".json"))
        for key, prior in (("original", "original"), ("adapter", "preserve")):
            actual = arms[key][mode]
            expected = old["arms"][prior]["skills"]
            if (
                actual["replies"][:24] != expected["replies"]
                or [i for i in actual["limited"] if i <= 24] != expected["limited"]
            ):
                raise ValueError(f"{host} {mode} {key} differs from the earlier study.")


def probe(rows, arm, pad):
    if len(rows) != len(study.SHAPES):
        raise ValueError("Missing first-token observations.")
    for row, (count, width, kind) in zip(rows, study.SHAPES, strict=True):
        if (row["rows"], row["width"], row["kind"], row["slot"]) != (
            count,
            width,
            kind,
            4 if count == 12 else 1,
        ):
            raise ValueError("Wrong padding, batch composition or target position.")
        if not all(math.isfinite(row[k]) for k in ("l", "u", "top")):
            raise ValueError("Nonfinite generation scores.")
        best = max(row["l"], row["u"])
        winners = [i for i, s in ((75, "l"), (84, "u")) if row[s] == best]
        if (
            row["top"] != best
            or row["tied"] != winners
            or row["token"] != winners[0]
            or row["text"] != {75: "l", 84: "u"}[winners[0]]
        ):
            raise ValueError("Inconsistent winner or tie.")
    for pos, data, i in (
        (0, arm["alone"], 16),
        (-1, arm["batch"], 16),
        (0, pad["alone"], 1),
        (1, pad["padded"], 6),
        (4, pad["batch"], 4),
    ):
        if data["replies"][i - 1] != rows[pos]["text"] or i in data["limited"]:
            raise ValueError("Complete answer differs from the first-token test.")


def audit(host, data, extra):
    pairs = study.pairs()
    spec = study.expected(host)
    followup = {
        **spec,
        "test": fingerprint(pairs[15:16]),
        "groups": [[1] * 12],
        "instruction": None,
        "padding": 1,
    }
    for record, expected, keys in (
        (data, spec, {"arms", "probe"}),
        (extra, followup, {"arms"}),
    ):
        if {k: v for k, v in record.items() if k not in keys} != expected:
            raise ValueError("The study identity, model, settings or groups changed.")
    if alone.tests(HERE / "flute.json") != pairs[15:16] or set(data["probe"]) != {
        "original",
        "adapter",
    }:
        raise ValueError("Wrong diagnostic question or methods.")
    scores = alone.score(pairs, data)
    padded = alone.score(pairs[15:16], extra)
    replay(host, data["arms"])
    switches = {}
    for key, rows in data["probe"].items():
        arm = extra["arms"][key]
        probe(rows, data["arms"][key], arm)
        replies = arm["alone"]["replies"] + arm["padded"]["replies"]
        switches[key] = [
            i
            for i in alone.PADS
            if replies[i - 1] != replies[i]
            or ((i - 1 in arm["padded"]["limited"]) != (i in arm["padded"]["limited"]))
        ]
    for key, s in scores.items():
        right = set(s["alone"]) & set(s["batch"])
        s["words"] = [
            word
            for i, word in enumerate(WORDS)
            if right.issuperset(range(25 + 6 * i, 31 + 6 * i))
        ]
        if key != "original":
            s["advance"] = s["pass"] and len(s["words"]) > len(
                scores["original"]["words"]
            )
    return {"scores": scores, "padding": padded, "switches": switches}


def report(runs=None):
    if runs is None:
        runs = {host: load(host) for host in study.HOSTS}
    if set(runs) != set(study.HOSTS):
        raise ValueError("The decision needs both hosts.")
    hosts = {host: audit(host, *inputs) for host, inputs in runs.items()}
    return {
        "hosts": hosts,
        "advance": {
            key: all(h["scores"][key]["advance"] for h in hosts.values())
            for key in METHODS[1:]
        },
        "new_changed": sorted(
            {
                i
                for h in hosts.values()
                for s in h["scores"].values()
                for i in s["changed"]
                if i > 24
            }
        ),
    }


def page():
    runs = {host: load(host) for host in study.HOSTS}
    results = report(runs)
    data = {"pairs": study.pairs(), "ask": alone.ASK, "runs": {}}
    for host, (raw, extra) in runs.items():
        data["runs"][host] = {
            "arms": {k: raw["arms"][k] for k in METHODS},
            "padded": {k: extra["arms"][k]["padded"] for k in ("original", "adapter")},
            "probe": raw["probe"],
            "scores": results["hosts"][host]["scores"],
        }
    return render("alone.html.in", data)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
