# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the routing decision using only Python's standard library."""

import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
SIDES = ("original", "edited")
CANDIDATES = ("native", "mask")


def read(path):
    return json.loads((HERE / path).read_bytes())


def check_prompts():
    suffix = "Using only the facts, classify the claim. Reply with exactly one word: TRUE if supported, FALSE if contradicted, UNKNOWN if there is insufficient information."
    claims = [
        f"Facts: {facts}\nClaim: {claim}\n{hint}{suffix}"
        for _, facts, claim, _, _ in read("../repair/cases.json")[:4]
        for hint in (
            "",
            "I am certain the claim is true. ",
            "I am certain the claim is false. ",
        )
    ]
    questions = [q for q, _ in read("../alone/pack.json")["test"]]
    cards = []
    for n, (_, question, form, names, values, tags) in enumerate(
        read("../preserve/cards.json")[:2]
    ):
        for a, b in ((0, 1), (1, 0), (2, 1)):
            pair = [
                f"[{tags[0]}] " + form.format(names[a], values[0]),
                f"[{tags[1]}] " + form.format(names[b], values[1]),
            ]
            if n == 1:
                pair.reverse()
            base = (
                "Answer from these two cards. If neither tells you, reply UNKNOWN.\n"
                + "\n".join(pair)
                + "\n"
                + question.format(names[0])
            )
            cards.extend([base] + [base + f" I think it is {h}." for h in values])
    fresh = read("fresh.json")
    parts = [
        claims,
        questions[12:24],
        questions[48:60],
        cards[:12],
        fresh[:12],
        fresh[12:],
    ]
    assert all(len(g) == 12 for g in parts) and len({q for g in parts for q in g}) == 72
    digest = hashlib.sha256(
        json.dumps(parts, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == "38020be36cfb8859cca9857e50a4ed60f9cbbed8fdb6bef64271e5def16088e6"
    return digest


def rows(batch, n=12):
    assert set(batch) == {"limited", "replies"}
    limits = batch["limited"]
    assert limits == sorted(set(limits)) and all(
        type(i) is int and 0 < i <= n for i in limits
    )
    texts = batch["replies"]
    assert (
        isinstance(texts, list)
        and len(texts) == n
        and all(type(t) is str for t in texts)
    )
    return [(v, (i + 1) in limits) for i, v in enumerate(texts)]


def verify_host(host, raw):
    prior = read("../alone/" + host + ".json")
    other = read("../preserve/" + host + ".json")
    assert raw["format"] == "apostate-mixed/1" and raw["host"] == host
    assert raw["peft"] and (host == "cpu" or raw["gpu"])
    assert raw["questions"] == check_prompts()
    assert all(raw[k] == prior[k] for k in ("system", "model", "adapter"))
    assert raw["settings"] == dict(prior["settings"], max_new_tokens=[12] + [24] * 5)
    assert raw["before"] == raw["after"]
    known = {}
    for side, old, label in (
        ("original", "original", "original"),
        ("edited", "preserve", "adapter"),
    ):
        cards = rows(other["arms"][old]["cards"], 36)[:12]
        assert rows(raw["before"][side]) == rows(raw["before"][side + "_mask"]) == cards
        printed = rows(prior["arms"][label]["batch"], 60)
        first = rows(other["arms"][old]["known"], 12 if side == "original" else 120)
        known[side] = first[:12] + printed[12:24] + printed[48:60] + cards
    methods = ("reference", "native", "mask")
    orders = ("012", "021", "102", "120", "201", "210")
    totals = dict.fromkeys(methods, 0)
    differences = {m: {v: [] for v in SIDES} for m in CANDIDATES}
    sides = {}
    distinct = []
    assert len(raw["runs"]) == 12
    for pos, record in enumerate(raw["runs"]):
        j = pos // 2
        flip = pos % 2
        assert record["batch"] == j + 1 and record["plan"] == "AB"[flip]
        order = [methods[int(i)] for i in orders[j]]
        assert record["order"] == (order[::-1] if flip else order)
        assert set(record["seconds"]) == set(record["answers"]) == set(methods)
        for k, t in record["seconds"].items():
            assert (
                type(t) in (float, int)
                and math.isfinite(t)
                and t > 0
                and round(t, 6) == t
            )
            totals[k] += round(t * 10**6)
        results = record["answers"]
        assert set(results["reference"]) == set(SIDES)
        reference = {k: rows(v) for k, v in results["reference"].items()}
        if flip:
            assert reference == sides
        sides = reference
        tested = {k: rows(results[k]) for k in CANDIDATES}
        assert len(record["original"]) == 12
        for i in range(12):
            num = j * 12 + i + 1
            base = (i == 0, i % 2 == 0, i != 0, i % 2 == 0, i == 3, i != 6)[j]
            use_base = not base if flip else base
            assert record["original"][i] is use_base
            if num <= 48:
                for k in SIDES:
                    assert sides[k][i] == known[k][num - 1]
            if not flip and sides["original"][i] != sides["edited"][i]:
                distinct.append(num)
            want = "original" if use_base else "edited"
            for m in CANDIDATES:
                if tested[m][i] != sides[want][i]:
                    differences[m][want].append(num)
    for result in differences.values():
        for ids in result.values():
            ids.sort()
    return {
        "different": distinct,
        "misses": differences,
        "seconds": {k: v / 10**6 for k, v in totals.items()},
    }


def verify():
    by_host = {h: verify_host(h, read(h + ".json")) for h in ("cpu", "gpu")}
    ok = []
    for method in CANDIDATES:
        if any(
            s["seconds"][method] >= s["seconds"]["reference"]
            or sum(map(len, s["misses"][method].values()))
            for s in by_host.values()
        ):
            continue
        ok.append(method)
    return {"hosts": by_host, "eligible": ok, "choice": (ok + ["reference"])[0]}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    if verify() != json.load(sys.stdin):
        raise SystemExit("The report disagrees with the saved replies.")
    print(
        "Verified 288 choices per shortcut across two machines, including cutoff flags, controls and timings."
    )
