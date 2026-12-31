# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute the paired scores and the decision from frozen rankings, using only Python."""

import json

from policy import calibrate, check_rank, paired

from archive import HERE, build, digest, people

METHODS = ("original", "compact", "trained")
DATA = "ddc1f4ed144bc5dfa7074a8eef2fbbefbb2bde1ac14b537bcd28679f008698bc"
# Frozen catalog policies, using the supplied language of the question.
CATALOG = {
    "original": [0.768543004989624, 0.6450220942497253],
    "compact": [0.897132933139801, 0.8197347521781921],
}


def score(ranks, labels, rule):
    first = []
    hits = []
    unsupported = []
    passes = []
    for i, (r, q) in enumerate(zip(ranks, labels, strict=True)):
        gold = q["line"]
        policy = (
            rule
            if isinstance(rule, dict)
            else {"metric": "score", "threshold": rule[i % 4 // 2]}
        )
        if r[0][0] == gold:
            first.append(i)
        hit, wrong = paired(r, gold, policy)
        if hit:
            hits.append(i)
        if wrong:
            unsupported.append(i)
        if hit and not wrong:
            passes.append(i)
    return {
        "first": len(first),
        "hits": len(hits),
        "unsupported": len(unsupported),
        "paired": len(passes),
        "en": sum(i % 4 < 2 for i in passes),
        "zh": sum(i % 4 >= 2 for i in passes),
        "people": sum(
            all(i + j in passes for j in range(4)) for i in range(0, len(labels), 4)
        ),
        "passed": passes,
    }


def analyze(data):
    docs, sets = build(people())
    if (
        data["data"] != DATA
        or digest([docs, sets]) != DATA
        or set(data["runs"]) != set(METHODS)
    ):
        raise ValueError("Check the archive and three encoders.")
    out = {}
    for k in METHODS:
        rows = data["runs"][k]
        rule = calibrate(rows["dev"], sets["dev"], len(docs))
        for r in rows["test"]:
            check_rank(r, len(docs))
        out[k] = {
            "rule": rule,
            "local": score(rows["test"], sets["test"], rule),
            "always": score(
                rows["test"], sets["test"], {"metric": "score", "threshold": -2}
            ),
        }
        if k in CATALOG:
            out[k]["catalog"] = score(rows["test"], sets["test"], CATALOG[k])
    a, b, c = (out[k]["local"] for k in METHODS)
    out["gained"] = sorted(set(c["passed"]) - set(a["passed"]))
    out["lost"] = sorted(set(a["passed"]) - set(c["passed"]))
    out["recommend"] = (
        c["paired"] > max(a["paired"], b["paired"])
        and c["en"] >= a["en"]
        and c["zh"] >= a["zh"]
        and c["unsupported"] <= a["unsupported"]
    )
    return out


def verify(path=HERE / "results.json"):
    data = json.loads(path.read_bytes())
    if data["summary"] != analyze(data):
        raise ValueError("Different cutoffs or test results.")
    return data


if __name__ == "__main__":
    data = verify()
    for k in METHODS:
        scores = data["summary"][k]
        print(k, scores["rule"])
        for policy in ("always", "catalog", "local"):
            if policy in scores:
                print(
                    policy, {m: n for m, n in scores[policy].items() if m != "passed"}
                )
    print("Recommend on this archive", data["summary"]["recommend"])
