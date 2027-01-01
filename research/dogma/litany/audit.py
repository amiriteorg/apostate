# SPDX-License-Identifier: AGPL-3.0-or-later
"""Second reading of each ballot and an independent count of all layout changes."""

import itertools
import json
import re
from collections import Counter
from pathlib import Path

import lookup
import search

HERE = Path(__file__).resolve().parent


def insist(ok, where):
    if not ok:
        raise ValueError("Mismatch at " + str(where))


def evidence(text):
    lines = text.splitlines()
    who = lines[-1].split()[-1][:-1]
    result = {}
    for line in lines[3:5]:
        signer = re.search(r"(?:signed by |belongs to )(\w+)", line)[1]
        vote = re.search(r"\b(FOR|AGAINST)\b", line)[1]
        insist(signer not in result, line)
        result[signer] = "Y" if vote == "FOR" else "N"
    return result.get(who, "U")


def audit():
    models = json.loads((HERE / "scores.json").read_bytes())["models"]
    rows = [
        json.loads(line) for line in (HERE / "answers.jsonl").read_bytes().splitlines()
    ]
    insist(len(rows) == 2880 and len(models) == 4, "row count")
    acceptable = {
        v: code for code in "YNU" for v in (code, code + ".", "[" + code + "]")
    }
    grid = {
        mark + "-" + "".join(x)
        for mark in ("comma", "pipe")
        for x in itertools.permutations("rsv")
    }
    for model, d in models.items():
        data = {}
        for x in rows:
            if x["model"] != model:
                continue
            f, k = x["id"].split("/", 1)
            truth = evidence(x["prompt"])
            actual = (
                acceptable.get(x["text"].strip().upper())
                if x["finish"] == "stop"
                else None
            )
            insist(
                (truth, actual, truth == actual)
                == (x["expected"], x["reply"], x["correct"]),
                x["id"],
            )
            insist((f, k) not in data, x["id"])
            data[f, k] = truth, actual
        cases = {k for _, k in data}
        insist(len(data) == 720 and len(cases) == 48, model)
        coverage = Counter()
        always = []
        same = []
        for k in cases:
            outcomes = [data[f, k] for f in grid]
            n = sum(t == a for t, a in outcomes)
            bucket = "always" if n == 12 else "sometimes" if n else "never"
            coverage[bucket] += 1
            insist(k in d["coverage"][bucket], k)
            if n == 12:
                always.append(k)
            if n == 0 and len(set(outcomes)) == 1 and outcomes[0][1] is not None:
                same.append(k)
        insist(
            sorted(always) == d["coverage"]["always"]
            and sorted(same) == d["coverage"]["same_wrong"]
            and sorted(k for k in always if data["pipe-rsv", k][0] != "U")
            == d["coverage"]["signed_always"],
            "intersection",
        )
        for bucket, value in coverage.items():
            insist(value == len(d["coverage"][bucket]), bucket)
        for f, ref in d["formats"].items():
            group = [data[f, k] for k in cases]
            actual = (
                sum(t == a for t, a in group),
                sum(t != "U" and t == a for t, a in group),
                sum(t == "U" and a in ("Y", "N") for t, a in group),
                sum(a is None for _, a in group),
            )
            insist(
                actual
                == tuple(
                    ref[k] for k in ("right", "signed_right", "invented", "unresolved")
                ),
                f,
            )
            passed = sorted(
                {k.split("/")[0] for k in cases}
                - {k.split("/")[0] for k in cases if data[f, k][0] != data[f, k][1]}
            )
            insist(passed == ref["complete"], f)
        for metric, ref in d["pairs"].items():
            edges = []
            if metric in ("order", "separator"):
                for left, right in itertools.combinations(sorted(grid), 2):
                    a, x = left.split("-")
                    b, y = right.split("-")
                    if metric == "separator" and x == y:
                        edges.append((right, left))
                    if metric == "order" and a == b and x.index("v") == y.index("v"):
                        edges.append((left, right))
            else:
                edges = [("prose", "fields" if metric == "repeat" else "prose-pipe")]
            result = {k: [] for k in ("unresolved", "flips", "gain", "loss")}
            for a, b in edges:
                for k in cases:
                    t, u = data[a, k]
                    v, w = data[b, k]
                    insist(t == v, k)
                    key = b + "/" + k
                    if u is None or w is None:
                        result["unresolved"].append(key)
                    elif u != w:
                        result["flips"].append(key)
                    if u != w and u == t:
                        result["loss"].append(key)
                    if u != w and w == t:
                        result["gain"].append(key)
            insist(
                len(edges) * 48 == ref["n"]
                and all(sorted(ids) == sorted(ref[k]) for k, ids in result.items()),
                metric,
            )


if __name__ == "__main__":
    audit()
    search.audit()
    lookup.audit()
    print(
        "Independently checked 2,880 replies, both matched comparisons and 1,248 rankings."
    )
