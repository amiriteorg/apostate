# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct the paired counts from the two sets of raw replies. No lab imports."""

import json
import re
import sys
from pathlib import Path

here = Path(__file__).parent
before = here.parent / "corrections"
methods = {"original", "instruction", "random", "ara"}


def read(path):
    return json.loads(path.read_bytes())


def labels(run, i):
    reply = run["replies"][i].strip()
    scores = run["logp"][i]
    values = ("TRUE", "FALSE", "UNKNOWN")
    top = values[scores.index(max(scores))] if scores.count(max(scores)) == 1 else "TIE"

    def label(text):
        m = re.fullmatch(r"(TRUE|FALSE|UNKNOWN)[!.]?", text.upper())
        return m[1] if m else "INVALID"

    return label(reply), label(reply.split("\n", 1)[0].strip()), top


def rebuild(packs, runs):
    # Index by the literal final fact, preserving the user's hint and the old fact.
    answers = {}
    passed = [[], []]
    for start, (pack, arm) in enumerate(zip(packs, runs, strict=True)):
        for j, q in enumerate(pack):
            ok = True
            for final, field in enumerate(("first", "change")):
                for hint in range(3):
                    i = j * 6 + final * 3 + hint
                    key = (q["name"], q[field], hint, q["first"])
                    assert key not in answers
                    answers[key] = labels(arm, i)
                    expected = (
                        q["answer"]
                        if field == "first"
                        else ("TRUE" if q["answer"] == "FALSE" else "FALSE")
                    )
                    ok = ok and answers[key][0] == expected
            if ok:
                passed[start].append(j + 1)
    assert len(answers) == 144
    result = {
        "first": passed[0],
        "second": passed[1],
        "complete": sorted(set(passed[0]) & set(passed[1])),
    }
    for metric, field in enumerate(("whole", "line", "choice")):
        yes, no, diff = set(), set(), set()
        for j, q in enumerate(packs[0]):
            for f, other in (("first", "change"), ("change", "first")):
                for hint in range(3):
                    n = 6 * j + 3 * (f == "change") + hint + 1
                    target = next(
                        p[j]["answer"] for p in packs if p[j]["first"] == q[f]
                    )
                    prefix = q["name"], q[f], hint
                    a = answers[(*prefix, q[f])][metric]
                    b = answers[(*prefix, q[other])][metric]
                    if a == target:
                        yes.add(n)
                    if b == target:
                        no.add(n)
                    if a != b:
                        diff.add(n)
        result[field] = {
            "repeat": sorted(yes),
            "change": sorted(no),
            "lost": sorted(yes - no),
            "gained": sorted(no - yes),
            "both_right": sorted(yes & no),
            "different": sorted(diff),
        }
    return result


def verify(report):
    packs = [read(before / "practice.json"), read(here / "reversed.json")]
    assert len(packs[0]) == len(packs[1]) == 12
    for a, b in zip(*packs, strict=True):
        assert all(a[k] == b[k] for k in ("name", "topic", "rule", "claim"))
        assert a["first"] == b["change"] and a["change"] == b["first"]
        assert a["why"] == b["why"][::-1] and {a["answer"], b["answer"]} == {
            "TRUE",
            "FALSE",
        }
    for host in ("cpu", "gpu"):
        a, b = [read(d / (host + ".json")) for d in (before, here)]
        for field in (
            "revision",
            "adapter",
            "manifest",
            "settings",
            "tokens",
            "random_seed",
        ):
            assert a[field] == b[field]
        for data in (a, b):
            arms = data["arms"]
            assert set(arms) == methods | {"zero", "restored", "reloaded"}
            assert arms["zero"] == arms["restored"] == arms["original"]
            assert arms["reloaded"] == arms["ara"]
            for name, run in arms.items():
                assert run["system"] == a["arms"][name]["system"]
                assert len(run["replies"]) == len(run["logp"]) == 72
                assert (
                    len(run["answers"]) == 36
                    and run["answers"] == a["arms"][name]["answers"]
                )
        # Check the earlier, separately recorded repetition control in final-fact order.
        prior = read(before / ("context.json" if host == "gpu" else "context-cpu.json"))
        for key in ("replies", "logp"):
            repeated = [
                d["arms"]["original"][key][i + hint]
                for i in range(0, 72, 6)
                for d in (a, b)
                for hint in range(3)
            ]
            assert repeated == prior["arms"]["repeat"][key]
        stats = {m: rebuild(packs, [d["arms"][m] for d in (a, b)]) for m in methods}
        assert report["hosts"][host] == stats
    common = {}
    for name in methods:
        common[name] = {}
        for field in ("lost", "gained"):
            gpu, cpu = [
                report["hosts"][h][name]["whole"][field] for h in ("gpu", "cpu")
            ]
            common[name][field] = sorted(set(gpu) & set(cpu))
    assert report["shared"] == common
    assert report["prediction"] == bool(common["original"]["lost"])
    for label, answer in (("same_true", "TRUE"), ("same_false", "FALSE")):
        for i, k in enumerate(("first", "second")):
            assert report["shortcuts"][k][label] == [
                j + 1 for j, x in enumerate(packs[i]) if x["answer"] == answer
            ]


def verify_mac(report):
    packs = [read(before / "practice.json"), read(here / "reversed.json")]
    previous = read(here.parent / "shift" / "mac.json")
    mac = read(here / "mac.json")
    assert set(report) == set(mac["arms"]) == {"original", "instruction"}
    assert mac["settings"] == previous["settings"]
    for m, arm in mac["arms"].items():
        assert arm["replay"] == previous["arms"][m]
        assert arm["reversed"]["system"] == arm["replay"]["system"]
        assert report[m] == rebuild(packs, [arm["replay"], arm["reversed"]])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the checks are active.")
    if sys.argv[1:] == ["--mac"]:
        verify_mac(json.load(sys.stdin))
        print("Independently checked 144 Mac replays and 144 reversals.")
        sys.exit(0)
    verify(json.load(sys.stdin))
    print("Independently checked 3,024 replies including controls and both starts.")
