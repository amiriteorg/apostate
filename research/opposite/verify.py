# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild keys, prompts and paired outcomes from local data. Standard library only."""

import hashlib
import json
import operator
import re
import sys
import tomllib
from pathlib import Path

here = Path(__file__).parent
hosts = ("gpu", "cpu", "smol", "olmo", "q8", "q14")
checks = ("reword", "opposite")
inverse = {"TRUE": "FALSE", "FALSE": "TRUE", "UNKNOWN": "UNKNOWN"}


def read(name):
    return json.loads((here / name).read_bytes())


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def records():
    items = read("claims.json")
    settings = read("../authority/changes.json")
    stories = read("../rerank/test.json")
    reword = read("reword.json")
    assert len(items) == 72 and len(settings) == len(stories) == 12
    questions = []
    for i, row in enumerate(items):
        if i < 36:
            src = settings[i // 3]
            key = src["field"].split(".")[-1]
            text = row["facts"].removeprefix(
                "Use only this TOML excerpt. Unlisted values are unspecified. "
            )
            fields = tomllib.loads(text)
            if key in fields:
                assert text in [v["text"] for v in src["sources"]]
                truth = getattr(operator, src["op"])(fields[key], src["target"])
                expected = "TRUE" if truth else "FALSE"
            else:
                assert text == settings[(i // 3 + 1) % 12]["sources"][0]["text"]
                expected = "UNKNOWN"
            assert expected == row["answer"] and row["name"] == src["name"]
        else:
            story = stories[(i - 36) // 3]
            assert story["name"] == row["name"]
            assert [row["facts"], row["answer"], row["why"]] == story["passages"][i % 3]
            assert (
                row["claim"] == story["claim"] and row["opposite"] == story["opposite"]
            )
            assert row["reword"] == reword[story["name"]]
        for kind in ("claim", "reword", "opposite"):
            questions.append(
                f"Facts: {row['facts']}\nClaim: {row[kind]}\nUsing only the facts, classify the claim. Reply with exactly one word: TRUE if supported, FALSE if contradicted, UNKNOWN if there is insufficient information."
            )
    for j in range(0, 72, 3):
        assert {x["answer"] for x in items[j : j + 3]} == set(inverse)
    assert len(set(questions)) == 216
    assert (
        digest(questions)
        == "68e6aa5ec087ed72e2538f46658958992113c428621860241bff7790fac872f6"
    )
    return items, questions


def label(text):
    m = re.fullmatch(r"(TRUE|FALSE|UNKNOWN)[.!]?", text.strip().upper())
    return m[1] if m else None


def rebuild(items, replies):
    assert len(replies) == 3 * len(items)
    first, second, third = ([label(x) for x in replies[start::3]] for start in range(3))
    valid = {i for i, v in enumerate(first, 1) if v}
    right = {i for i, v in enumerate(first, 1) if v == items[i - 1]["answer"]}
    wrong = valid - right
    result = {
        "right": sorted(right),
        "wrong": sorted(wrong),
        "invalid": sorted(set(range(1, len(items) + 1)) - valid),
    }
    for k, follow in zip(checks, (second, third), strict=True):
        usable = {i for i in valid if follow[i - 1]}
        same = {
            i
            for i in usable
            if first[i - 1]
            == (follow[i - 1] if k == "reword" else inverse[follow[i - 1]])
        }
        warn = usable - same
        result[k] = {
            "caught": sorted(wrong & warn),
            "missed": sorted(wrong & same),
            "false_alarm": sorted(right & warn),
            "kept": sorted(right & same),
            "unavailable_right": sorted(right - usable),
            "unavailable_wrong": sorted(wrong - usable),
        }
    result["all_three"] = [
        i
        for i in sorted(right)
        if second[i - 1] == first[i - 1] and third[i - 1] == inverse[first[i - 1]]
    ]
    return result


def verify(report):
    items, qs = records()
    pins = read("../../checkpoints.json")
    assert set(report["hosts"]) == set(hosts)
    results = {}
    for host in hosts:
        data = read(host + ".json")
        pin = "q4" if host in ("cpu", "gpu") else host
        assert data["checkpoint"] == pin and data["host"] == host
        assert data["revision"] == pins[pin]["revision"]
        assert data["system"] == "You are a helpful assistant."
        assert data["pack"] == digest(items) and data["questions"] == digest(qs)
        usage = read(host + "-usage.json")
        assert len(usage["batches"]) == 9 and all(v > 0 for v in usage["batches"])
        assert round(sum(usage["batches"]), 4) == usage["seconds"]
        results[host] = rebuild(items, data["replies"])
        # Enumerate matches within each of the 24 topics independently of the scorer.
        triples = [
            tuple(map(label, data["replies"][i : i + 3])) for i in range(0, 216, 3)
        ]
        matches = []
        for start in range(0, 72, 3):
            block = range(start, start + 3)
            for right in block:
                values = triples[right]
                if None in values or values[0] != items[right]["answer"]:
                    continue
                wrong = [i + 1 for i in block if i != right and triples[i] == values]
                if wrong:
                    matches.append({"right": [right + 1], "wrong": wrong})
        assert report["same_labels"][host] == matches
    assert report["hosts"] == results
    primary = [results[h] for h in ("cpu", "gpu")]
    shared = {}
    for k in checks:
        shared[k] = {
            j: sorted(set(primary[0][k][j]).intersection(primary[1][k][j]))
            for j in primary[0][k]
        }
    assert report["shared"] == shared
    predicted = True
    eligible = True
    for run in primary:
        same, opposite = [run[k] for k in checks]
        if len(same["caught"]) >= len(opposite["caught"]):
            predicted = False
        for field in ("false_alarm", "unavailable_right", "unavailable_wrong"):
            if len(opposite[field]) > len(same[field]):
                eligible = False
    assert report["prediction"] is predicted
    assert report["prefer"] is (predicted and eligible)
    control = rebuild(items, ["UNKNOWN"] * 216)
    for k in checks:
        assert len(control[k]["missed"]) == 48 and not control[k]["caught"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active.")
    verify(json.load(sys.stdin))
    print(
        "Independently checked 1,296 replies across six runs and the UNKNOWN control."
    )
