# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild first-use decisions, budgets and gains from the saved generations. Read JSON on stdin."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.change.verify import NAMES, PAIRS, claim_keys, recount
from research.once.verify import decode, digest

HERE = Path(__file__).parent
COLUMNS = [
    v + "-" + a
    for v in ("joint", "focus-A", "focus-B", "solo-A", "solo-B")
    for a in NAMES
]
PINS = "7f6ab3d3208efc21a2509dd8672d1e8838e934c189b6cfb49dcacc97b0eef46a"
SOURCE = "164500737b66ce348537f9ca8350932037410d6d46cd261d253fa464afe654fb"
QUESTIONS = "91cba4022e49db138f29262e9ab197ebd18bbdc57f8123934d32f8b86ec94d45"


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def check(host, data):
    fields = load("../labels/" + host)
    del fields["answers"], fields["groups"]
    fields.update(format="apostate-split/1", cases=SOURCE, questions=QUESTIONS)
    fields["settings"]["batch_size"] = 24
    assert {k: v for k, v in data.items() if k not in ("groups", "answers")} == fields
    pins = load("inputs")
    assert digest(pins) == PINS
    labels, misses = grid(host, data, pins, load("pieces"), COLUMNS, (6, 12, 12))
    (g,) = data["groups"]
    for offset in range(0, 30, 6):
        for u, v, side in PAIRS:
            for a, b in zip(
                g[COLUMNS[u + offset]], g[COLUMNS[v + offset]], strict=True
            ):
                expected = 0 if (offset, side) in ((18, 1), (24, 0)) else 1
                assert sum(x != y for x, y in zip(a, b, strict=True)) == expected
    return labels, misses


def grid(host, data, pins, table, columns, blocks):
    """Check all saved tokens, masks and mixed replays for one 24-row run."""
    (g,) = data["groups"]
    assert set(g) == set(columns) | {"trials"}
    assert {k: digest(g[k]) for k in columns} == pins[
        "small" if host == "small" else "4b"
    ]
    raw = data["answers"]
    assert len(set(map(digest, raw))) == len(raw)
    labels = [decode(x, table) for x in raw]
    count = len(columns)
    assert len(g["trials"]) == 2 * count and sum(blocks) == count
    offsets = []
    for size in blocks:
        offsets.extend([(len(offsets), size)] * size)
    active, misses = set(), []
    for i, t in enumerate(g["trials"]):
        j = i % count
        first, size = offsets[j]
        indices = (
            [j] * 24
            if i < count
            else [first + (j - first + row) % size for row in range(24)]
        )
        rows = [g[columns[k]][row] for row, k in enumerate(indices)]
        width = max(map(len, rows))
        mask = digest([[0] * (width - len(r)) + [1] * len(r) for r in rows])
        assert t == {
            "name": columns[i] if i < count else "mix-" + str(i - count + 1),
            "width": width,
            "original": t["original"],
            "input_sha256": digest([[151643] * (width - len(r)) + r for r in rows]),
            "mask_sha256": mask,
        }
        assert mask == g["trials"][first]["mask_sha256"]
        for n, (ref, k) in enumerate(zip(t["original"], indices, strict=True)):
            assert type(ref) is int and 0 <= ref < len(labels)
            active.add(ref)
            if ref != g["trials"][k]["original"][n]:
                misses.append([1, n + 1, columns[k]])
    assert active == set(range(len(raw)))
    return labels, misses


def recount_run(host, data):
    cases = load("claims")
    assert digest(cases) == SOURCE
    keys = claim_keys(cases)
    text, misses = check(host, data)
    result = {"misses": misses, "duplicates": [], "costs": {}, "changes": {}}
    (g,) = data["groups"]
    for method, starts in (
        ("joint", [0]),
        ("focus", [6, 12]),
        ("solo", [18, 24]),
        ("reuse", [18, 24]),
    ):
        outputs = [[] for _ in NAMES]
        calls = inputs = generated = 0
        for row in range(24):
            cache = {}
            for state in range(6):
                answers = []
                for start in starts:
                    pos = start + state
                    ids = tuple(g[COLUMNS[pos]][row])
                    ref = g["trials"][pos]["original"][row]
                    if method == "reuse" and ids in cache:
                        original, idx = cache[ids]
                        if ref != original:
                            result["duplicates"].append(
                                [row + 1, COLUMNS[pos], COLUMNS[idx]]
                            )
                        ref = original
                    else:
                        cache[ids] = ref, pos
                        calls += 1
                        inputs += len(ids)
                        generated += len(data["answers"][ref]["ids"])
                    answers.append(text[ref])
                if method == "joint":
                    reply = answers[0]
                elif set(answers) <= {"YES", "NO"}:
                    reply = "A {} B {}".format(*answers)
                else:
                    reply = ""
                outputs[state].append(reply)
            if method == "reuse":
                assert len(cache) == 6
        result["costs"][method] = {"calls": calls, "input": inputs, "output": generated}
        new = result[method] = recount(outputs, keys=keys)
        old = result["joint"]
        if method != "joint":
            result["changes"][method] = {
                key: {
                    "gained": [v for v in new[key] if v not in old[key]],
                    "lost": [v for v in old[key] if v not in new[key]],
                }
                for key in (
                    "correct",
                    "complete",
                    "update",
                    "control",
                    "invalid",
                    "drift",
                    "control_drift",
                )
            }
    return result


def passed(z):
    old, new = z["joint"], z["solo"]
    a, b = [
        sum(z["costs"][m][k] for k in ("input", "output")) for m in ("joint", "solo")
    ]
    return (
        not z["misses"]
        and set(old["update"]) < set(new["update"])
        and set(old["control"]) <= set(new["control"])
        and len(old["complete"]) <= len(new["complete"])
        and all(set(new[k]) <= set(old[k]) for k in ("drift", "invalid"))
        and a * len(new["update"]) >= b * len(old["update"])
    )


def serial(host, batch, data):
    """Match the actual one-at-a-time calls to batch rows. Rebuild every cache lookup."""
    assert {k: v for k, v in data.items() if k not in ("calls", "results")} == {
        "format": "apostate-ask-split/1",
        "model": batch["model"],
        "system": batch["system"],
        "reuse": True,
        "questions": "30fc87158fe7364a18c7d20f3275d78fbe549f7bab9d1c33939a0ecdb93a7d12",
        "settings": {**batch["settings"], "batch_size": 1},
    }
    (g,) = batch["groups"]
    pins = load("inputs")
    assert digest(pins) == PINS and host in ("cpu", "gpu")
    assert {c: digest(g[c]) for c in COLUMNS} == pins["4b"]
    assert len(data["calls"]) == 288 and len(data["results"]) == 144
    table = load("pieces")
    records = {"joint": [[] for _ in NAMES], "reuse": [[] for _ in NAMES]}
    totals = {k: {"calls": 0, "input": 0, "output": 0} for k in records}
    n = 0
    changed = []
    for i in range(24):
        seen = {}
        for j in range(6):
            row = data["results"][i * 6 + j]
            answers, refs = {}, {}
            for key, offset in (("joint", 0), ("A", 18), ("B", 24)):
                col = offset + j
                ids = g[COLUMNS[col]][i]
                signature = digest(ids)
                if signature not in seen:
                    seen[signature] = n
                    call = data["calls"][n]
                    assert call == {
                        "view": key,
                        "input": signature,
                        "tokens": len(ids),
                        "reply": call["reply"],
                    }
                    if (
                        call["reply"]
                        != batch["answers"][g["trials"][col]["original"][i]]
                    ):
                        changed.append([i + 1, COLUMNS[col]])
                    cost = totals["joint" if key == "joint" else "reuse"]
                    cost["calls"] += 1
                    cost["input"] += len(ids)
                    cost["output"] += len(call["reply"]["ids"])
                    n += 1
                refs[key] = seen[signature]
                label = decode(data["calls"][refs[key]]["reply"], table)
                if key == "joint":
                    records["joint"][j].append(label)
                else:
                    answers[key] = label if label in ("YES", "NO") else None
            assert row == {**answers, "calls": refs}
            records["reuse"][j].append("A {A} B {B}".format(**answers))
    assert n == 288 and all(t["calls"] == 144 for t in totals.values())
    keys = claim_keys(load("claims"))
    return {
        "changed": changed,
        "costs": totals,
        **{k: recount(v, keys=keys) for k, v in records.items()},
    }


def order(batch, data):
    """Check all four disjunctions, including correct controls, in both clause orders."""
    cases = [(i, c) for i, c in enumerate(load("claims")) if c["rule"] == "outside"]
    lines = list(map(json.loads, (HERE / "order.jsonl").read_text().splitlines()))
    assert [i + 1 for i, c in cases] == [1, 3, 15, 21]
    assert (
        digest(lines)
        == "c1744c01086572128a8254532afac473246ad09d247487bd141a68421e300884"
    )
    assert {k: v for k, v in data.items() if k not in ("calls", "results")} == {
        "format": "apostate-ask-split/1",
        "model": batch["model"],
        "system": batch["system"],
        "reuse": False,
        "questions": digest(lines),
        "settings": {**batch["settings"], "batch_size": 1},
    }
    calls = data["calls"]
    assert len(calls) == 48 and len(data["results"]) == 24
    assert (
        digest([(c["input"], c["tokens"]) for c in calls])
        == "c144770f07c2d29e9863e09d10c0c46532da9bb16fb066cfb56ed5ef315cb01e"
    )
    table = load("pieces")
    totals = {k: [0, 0, 0] for k in ("below", "within", "above")}
    changed = []
    items = []
    (g,) = batch["groups"]
    for ix, (n, case) in enumerate(cases):
        low, high = case["limits"]
        for j in range(3):
            start = 6 * ix + j
            a, b = lines[start], lines[start + 3]
            left, right = a["claim"].split(" has ")[1][:-1].split(" or ")
            assert b == {**a, "claim": f"The {case['place']} has {right} or {left}."}
            for k, letter in enumerate("AB"):
                number = case[letter][j]
                assert (
                    a[letter] == f"The {case['place']} has {number} {case['things']}."
                )
                region = (
                    "above" if number > high else "below" if number < low else "within"
                )
                key = "NO" if region == "within" else "YES"
                values = []
                for order_index, index in enumerate((start, start + 3)):
                    record = data["results"][index]
                    assert record["calls"] == {"A": 2 * index, "B": 2 * index + 1}
                    raw = calls[2 * index + k]
                    assert raw["view"] == letter
                    value = decode(raw["reply"], table)
                    value = value if value in ("YES", "NO") else None
                    assert value == record[letter]
                    values.append(value)
                    if order_index == 0:
                        col = (18, 24)[k] + ((0, 1, 4), (0, 2, 5))[k][j]
                        assert raw["input"] == digest(g[COLUMNS[col]][n])
                        ref = g["trials"][col]["original"][n]
                        if raw["reply"] != batch["answers"][ref]:
                            changed.append([n + 1, letter, number])
                    totals[region][order_index] += int(value == key)
                totals[region][2] += 1
                items.append([n + 1, letter, number, key, *values])
    return {"totals": totals, "changed": changed, "items": items}


def verify(report):
    results = {h: recount_run(h, load(h)) for h in ("cpu", "gpu", "small")}
    assert report == {
        "hosts": results,
        "passed": all(passed(results[h]) for h in ("cpu", "gpu")),
    }
    print(
        "Verified 720 prompts on three setups, 4,320 generations, mixed repeats, cache decisions and token costs."
    )

    small = load("small")
    labels, _ = check("small", small)
    cols = [
        [labels[ref] for ref in trial["original"]]
        for trial in small["groups"][0]["trials"][:6]
    ]
    relaxed = recount(cols, True, keys=claim_keys(load("claims")))
    print(
        "Exploratory 1.7B recount allowing colons.",
        len(relaxed["invalid"]),
        "invalid,",
        len(relaxed["update"]),
        "joint updates.",
    )
    for host in ("cpu", "gpu"):
        row = serial(host, load(host), load("serial-" + host))
        swap = order(load(host), load("order-" + host))
        print(
            host,
            "48 calls checking clause order.",
            swap["totals"],
            "Differences from batch",
            swap["changed"],
        )
        print(
            host,
            "288 single calls verified.",
            len(row["joint"]["update"]),
            "joint updates and",
            len(row["reuse"]["update"]),
            "with reuse. Differences from batch",
            row["changed"],
        )


def tokenizers(folders):
    from transformers import AutoTokenizer

    import split_study as study
    from long_tokens import make
    from protocol import short_answers

    pieces = load("pieces")
    observed = {}
    for folder, hosts in zip(folders, (("cpu", "gpu"), ("small",)), strict=True):
        t = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        short_answers(t, "qwen3")
        expected, _ = study.plan(t, "cpu", study.questions(study.examples()))
        for host in hosts:
            run = load(host)
            (g,) = run["groups"]
            assert {k: g[k] for k in COLUMNS} == expected
            evidence = (
                [run]
                if host == "small"
                else [run, load("serial-" + host), load("order-" + host)]
            )
            if host != "small":
                import ask_split
                import opinion_study

                lines = list(
                    map(json.loads, (HERE / "order.jsonl").read_text().splitlines())
                )
                prompts = [ask_split.prompts(x)[k] for x in lines for k in "AB"]
                batch = next(ask_split.batches(t, "cpu", run["system"], prompts, 48))
                assert [(digest(q), len(q)) for q in opinion_study.unpad(batch)] == [
                    (x["input"], x["tokens"]) for x in evidence[-1]["calls"]
                ]
            for k, v in make(t, evidence).items():
                assert pieces[k] == v
                observed[k] = v
    assert observed == pieces
    print("Verified all prompt IDs and generated prefixes with both local tokenizers.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to check assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizers", nargs=2, type=Path)
    args = p.parse_args()
    verify(json.load(sys.stdin))
    if args.tokenizers:
        tokenizers(args.tokenizers)
