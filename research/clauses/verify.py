# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount from token IDs using only the standard library. Read clauses_report.py output on stdin."""

import argparse
import json
import sys
from itertools import permutations
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.change.verify import check_calls, metadata, mismatches
from research.once.verify import decode, digest

HERE = Path(__file__).parent
VIEWS = ("lower-first", "upper-first", "lower", "upper")
NAMES = tuple(f"{k}-{i}" for k in VIEWS for i in range(1, 5))
SOURCE = "b655b99836c3e553941e26366b61b0eecc61c5ba140d1db100017b484061acf4"
PINS = "5c82d64ad1548bc5ce82562f86e41bce26e0ced8ae94fde68ea69d9b622c3f02"
QUESTIONS = "628314fe5d28b8f94cd7ec661d7f1df975faeb8507a26988846908effcddc247"
SINGLE = "0eba593dbf950ce1f0e0a63a2d15f8c93a36f2ec54998e4c6beadcca53334958"


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def meta(host):
    data = metadata(host)
    data.update(format="apostate-clauses/1", cases=SOURCE, questions=QUESTIONS)
    return data


def truth():
    cases = load("claims")
    assert digest(cases) == SOURCE
    result = {}
    orders = set()
    for i, c in enumerate(cases, 1):
        a, b = c["limits"]
        order = []
        for j, n in enumerate(c["values"], 1):
            order.append(
                0 if n in range(a) else 1 if n > b else 2 if n in (a, b) else 3
            )
            key = "NO" if n in range(a, b + 1) else "YES"
            result[f"{i}-{j}"] = (
                key,
                key,
                "YES" if n < a else "NO",
                "YES" if n > b else "NO",
            )
        orders.add(tuple(order))
    assert len(cases) == 24 and orders == set(permutations(range(4)))
    assert sum(c["limits"][0] in c["values"] for c in cases) == 12
    assert sum(c["label"] == "B" for c in cases) == 12
    return result


def answers(cols):
    result = {}
    for i, row in enumerate(zip(*cols[:16], strict=True), 1):
        for j, words in enumerate(
            zip(*[row[k : k + 4] for k in range(0, 16, 4)], strict=True), 1
        ):
            result[f"{i}-{j}"] = tuple(w if w in ("YES", "NO") else None for w in words)
    return result


def recount(cols):
    keys = truth()
    got = answers(cols)
    assert got.keys() == keys.keys()
    good = {
        k: []
        for k in (
            *VIEWS,
            "both",
            "parts",
            "joined",
            "first_only",
            "second_only",
            "invalid",
            "unscored",
            "flip",
        )
    }
    for name, y in keys.items():
        w = got[name]
        for j, v in enumerate(VIEWS):
            if w[j] is None:
                good["invalid"].append(name + "-" + v)
            if w[j] == y[j]:
                good[v].append(name)
        if w[0] == w[1] == y[0]:
            good["both"].append(name)
        if None in w[:2]:
            good["unscored"].append(name)
        elif w[0] != w[1]:
            good["flip"].append(name)
            if y[0] == "YES":
                position = y[2:].index("YES")
                good[
                    "first_only" if position == w[:2].index("YES") else "second_only"
                ].append(name)
        if w[2:] == y[2:]:
            good["parts"].append(name)
        if None not in w[2:] and (w[2:].count("NO") == 2) == (y[0] == "NO"):
            good["joined"].append(name)
    good["masked"] = [n for n in good["joined"] if n not in good["parts"]]
    good["missed"] = [n for n in good["parts"] if n not in good["both"]]
    good["complete"] = [
        i for i in range(1, 25) if all(f"{i}-{j}" in good["both"] for j in range(1, 5))
    ]
    return good


def costs(groups, calls):
    result = {}
    for name, start, end in (
        ("lower-first", 0, 4),
        ("upper-first", 4, 8),
        ("joined", 8, 16),
    ):
        inputs = [len(t) for k in NAMES[start:end] for t in groups[0][k]]
        outputs = [len(r["ids"]) for call in calls[start:end] for r in call["rows"]]
        assert len(inputs) == len(outputs) == (192 if start == 8 else 96)
        result[name] = {
            "calls": len(inputs),
            "input": sum(inputs),
            "output": sum(outputs),
        }
    return result


def single(host, batch, data):
    expected = meta(host)
    del expected["control"]
    cases = load("claims")
    expected.update(host="local", questions=SINGLE, cases=[cases[0], cases[3]])
    expected["settings"]["batch_size"] = 1
    groups = [{name: [batch["groups"][0][name][i]] for name in NAMES} for i in (0, 3)]
    assert data["groups"] == groups
    check_calls(data, expected, groups, names=NAMES, pieces=load("pieces"))
    assert not mismatches(data["runs"])
    return [
        (phase, n + 1, name)
        for phase in ("original", "edited")
        for j, n in enumerate((0, 3))
        for i, name in enumerate(NAMES)
        if data["runs"][phase][j * 16 + i]["rows"][0]
        != batch["runs"][phase][i]["rows"][n]
    ]


def application(batch, data):
    """Match the two fresh calls on every fact to the registered questions, independently of the model runner."""
    assert {k: v for k, v in data.items() if k not in ("calls", "results")} == {
        "format": "apostate-ask-or/1",
        "model": batch["model"],
        "system": batch["system"],
        "questions": "bc9444de725045355563bdc2cae98017a2e4be4f2eccbda7a2e9b8bd0b132f5e",
        "settings": {**batch["settings"], "batch_size": 1},
    }
    assert len(data["calls"]) == 192 and len(data["results"]) == 96
    table = load("pieces")
    different = []
    correct = []
    parts = []
    for i, (name, key) in enumerate(truth().items()):
        row, j = divmod(i, 4)
        pair = []
        for k, side in enumerate(("left", "right")):
            call = data["calls"][2 * i + k]
            idx = 8 + k * 4 + j
            ids = batch["groups"][0][NAMES[idx]][row]
            assert call == {
                "view": side,
                "tokens": len(ids),
                "input": digest(ids),
                "reply": call["reply"],
            }
            w = decode(call["reply"], table)
            pair.append(w if w in ("YES", "NO") else None)
            if call["reply"] != batch["runs"]["original"][idx]["rows"][row]:
                different.append([name, side])
        answer = None if None in pair else ("YES" if "YES" in pair else "NO")
        assert data["results"][i] == {
            "left": pair[0],
            "right": pair[1],
            "answer": answer,
        }
        if answer == key[0]:
            correct.append(name)
        if tuple(pair) == key[2:]:
            parts.append(name)
    return {"correct": correct, "parts": parts, "different": different}


def check(host, data, scores):
    groups = data["groups"]
    pins = load("inputs")
    assert digest(pins) == PINS
    assert [{k: digest(x) for k, x in g.items()} for g in groups] == pins[
        "small" if host == "small" else "4b"
    ]
    for k in range(4):
        for x, y in zip(groups[0][NAMES[k]], groups[0][NAMES[4 + k]], strict=True):
            assert sorted(x) == sorted(y)
    cols = check_calls(data, meta(host), groups, names=NAMES, pieces=load("pieces"))
    runs = data["runs"]
    a = recount(cols["original"])
    result = {
        "original": a,
        "misses": mismatches(runs),
        "costs": {"original": costs(groups, runs["original"])},
    }
    print(
        host,
        len(a["both"]),
        "both orders,",
        len(a["parts"]),
        "both parts,",
        len(a["missed"]),
        "combined failures with both parts right.",
    )
    if host == "small":
        assert scores == result
        return
    b = recount(cols["edited"])
    result.update(
        edited=b,
        changes={},
        witness=[runs[k][-1]["rows"][8] for k in ("original", "edited")],
    )
    result["costs"]["edited"] = costs(groups, runs["edited"])
    for k in (*VIEWS, "both", "complete", "flip", "invalid", "joined", "parts"):
        result["changes"][k] = {
            "gained": sorted(set(b[k]) - set(a[k]), key=b[k].index),
            "lost": sorted(set(a[k]) - set(b[k]), key=a[k].index),
        }
    assert scores == result
    app = application(data, load("ask-" + host))
    print(
        host,
        len(app["correct"]),
        "correct fresh OR results,",
        len(app["parts"]),
        "both parts correct. Differences",
        app["different"],
    )
    diff = single(host, data, load("single-" + host))
    print(
        host,
        len(b["both"]),
        "edited,",
        len(result["misses"]),
        "replay differences. Individual vs batch",
        diff,
    )
    return (
        not result["misses"]
        and [cols[k][-1][8] for k in ("original", "edited")] == ["TRUE", "FALSE"]
        and all(set(b[k]) > set(a[k]) for k in ("both", "complete"))
        and set(b["flip"]) < set(a["flip"])
        and set(b["invalid"]) <= set(a["invalid"])
        and all(set(b[k]) >= set(a[k]) for k in (*VIEWS, "joined"))
    )


def tokenizers(folders):
    from transformers import AutoTokenizer

    import clauses_study as study
    from long_tokens import make
    from protocol import short_answers

    pieces = load("pieces")
    table = {}
    for folder, hosts in zip(folders, (("cpu", "gpu"), ("small",)), strict=True):
        tok = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, padding_side="left"
        )
        short_answers(tok, "qwen3")
        expected, _ = study.inputs(
            tok, "cpu", study.questions(study.examples()), 24, hosts[0] == "cpu"
        )
        for host in hosts:
            run = load(host)
            assert run["groups"] == expected
            for record in [run] + (
                [load("single-" + host), load("ask-" + host)] if host != "small" else []
            ):
                for key, value in make(tok, record).items():
                    assert pieces[key] == value
                    table[key] = value
    assert table == pieces
    print("Rebuilt the inputs and every output prefix with both tokenizers.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O so assertions check every reply.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path, metavar=("QWEN_4B", "QWEN_1_7B"))
    args = p.parse_args()
    report = json.load(sys.stdin)
    assert set(report) == {"hosts", "passed"} and set(report["hosts"]) == {
        "cpu",
        "gpu",
        "small",
    }
    results = [check(h, load(h), report["hosts"][h]) for h in ("cpu", "gpu", "small")]
    assert report["passed"] is all(results[:2])
    if args.tokenizers:
        tokenizers(args.tokenizers)
    print(
        "Verified 384 prompts, 3,840 study replies, 96 activation replies, 256 individual calls and 384 follow-up calls."
    )
