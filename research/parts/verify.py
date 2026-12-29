# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount from the registered inputs and token records with only the standard library."""

import hashlib
import json
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).parent
VIEWS = ["first", "second", "pair", "reverse", "code"]
NAMES = [v + "-" + k for v in VIEWS for k in "ABC"]
LABELS = {"YES", "NO", "UNKNOWN"}
HOSTS = ["cpu", "gpu", "small"]
PINS = [
    (
        "25887bffc9e412f988e3e1d6d4d4b6e5034f0f2b38b226a941a319f96d4d3671",
        "1ef030ebdfa39c71eb81c3018de88fb84578d8b5799df5756b23f3187638a126",
        "ca44999b620b609bab077318f7492ff1912e1051c3d325f637b395015ac2aae0",
    ),
    (
        "dd5c3f22bf8f1de8b85b0cb79bb61652726a483091b7f6a0acc711904196ff61",
        "60e166baffbbf2d77e92f355a07cb5d7a4e3bf7db83df4071df2f8bda17e4f5d",
        "743c77f6ce83416be00df39e90467f0b7a2b78276e66e81ca45bfb183d7451a6",
    ),
]


def load(file, holdout=False):
    return json.loads(((HERE / "holdout" if holdout else HERE) / file).read_bytes())


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def questions(holdout=False):
    prefix = "parts-test" if holdout else "parts"
    cases = load("claims.json", holdout)
    assert len(cases) == 18 and digest(cases) == PINS[holdout][0]
    keys = {}
    for i, c in enumerate(cases, 1):
        lo, hi = (c["limits"] + [0, 0])[:2]
        valid = {
            v
            for v in range(2, 10)
            if {
                "above": v > lo,
                "below": v < lo,
                "even": not v % 2,
                "odd": bool(v % 2),
                "inside": v in range(lo, hi + 1),
                "outside": v < lo or v > hi,
            }[c["rule"]]
        }
        for k, options in c["options"].items():
            a, b = ["YES" if v in valid else "NO" for v in options]
            verdict = ["NO", "UNKNOWN", "YES"][len(valid.intersection(options))]
            keys[f"{i}-{k}"] = {
                "first": a,
                "second": b,
                **dict.fromkeys(["pair", "reverse", "code", "joined"], verdict),
            }
    for start in [1, 7, 13]:
        ids = range(start, start + 6)
        assert {tuple(keys[f"{n}-{k}"]["pair"] for k in "ABC") for n in ids} == set(
            permutations(LABELS)
        )
        assert (
            sum(
                keys[f"{n}-{k}"]["pair"] == "UNKNOWN"
                and keys[f"{n}-{k}"]["first"] == "YES"
                for n in ids
                for k in "ABC"
            )
            == 3
        )
    lines = (HERE.parent / f"huggingface/data/{prefix}.jsonl").read_bytes().splitlines()
    assert len(lines) == 270
    prompts = [[] for _ in cases]
    for j, line in enumerate(lines):
        a, b = divmod(j, 18)
        view, k = NAMES[a].split("-")
        row = json.loads(line)
        name = f"{prefix}-{b + 1:02d}"
        assert row == {
            "id": f"{name}-{view}-{k.lower()}",
            "case_id": name,
            "row": b + 1,
            "letter": k,
            "view": view,
            "expected": keys[f"{b + 1}-{k}"][view],
            "protocol": "apostate-parts/1",
            "system": "You are a helpful assistant.",
            "prompt": row["prompt"],
        }
        prompts[b].append(row["prompt"])
    assert digest(prompts) == PINS[holdout][1]
    return keys


def decode(answer, table):
    ids = answer["ids"]
    assert set(answer) == {"text", "ids", "limited"} and 0 < len(ids) <= 12
    assert all(type(v) is int and v >= 0 for v in ids)
    assert not {151643, 151645}.intersection(ids[:-1])
    assert answer["limited"] is (ids[-1] not in {151643, 151645})
    assert not answer["limited"] or len(ids) == 12
    text = bytes(b for token in ids for b in table[str(token)]).decode(errors="replace")
    assert text == answer["text"]
    if answer["limited"]:
        return "cut"
    return text.strip() if text.strip() in LABELS else "format"


def records(host, table, holdout=False):
    data = load(host + ".json", holdout)
    old = load("../neutral/" + host + ".json")
    expected = {k: v for k, v in old.items() if k not in ("groups", "answers")}
    expected.update(
        format="apostate-parts/1", cases=PINS[holdout][0], questions=PINS[holdout][1]
    )
    expected["settings"]["max_new_tokens"] = 12
    assert {k: v for k, v in data.items() if k not in ("groups", "answers")} == expected
    pins = load("inputs.json", holdout)
    assert digest(pins) == PINS[holdout][2]
    (g,) = data["groups"]
    assert set(g) == set(NAMES) | {"trials"}
    assert {k: digest(g[k]) for k in NAMES} == pins[
        "small" if host == "small" else "4b"
    ]
    answers = data["answers"]
    assert len({digest(a) for a in answers}) == len(answers)
    decoded = [decode(a, table) for a in answers]
    assert len(g["trials"]) == 30
    missed = []
    used = set()
    cells = {}
    tokens = Counter()
    lengths = {}
    for j, t in enumerate(g["trials"]):
        band = j % 15
        start = band // 6 * 6
        size = 3 if start == 12 else 6
        name = NAMES[j] if j < 15 else f"mix-{j - 14}"
        cols = [j] * 18 if j < 15 else [start + (band + i) % size for i in range(18)]
        batch = [g[NAMES[col]][i] for i, col in enumerate(cols)]
        w = max(map(len, batch))
        ids = t["original"]
        assert t == {
            "name": name,
            "original": ids,
            "width": w,
            "input_sha256": digest([[151643] * (w - len(r)) + r for r in batch]),
            "mask_sha256": digest([[0] * (w - len(r)) + [1] * len(r) for r in batch]),
        }
        for i, (ref, col) in enumerate(zip(ids, cols, strict=True)):
            assert type(ref) is int and 0 <= ref < len(answers)
            used.add(ref)
            if j < 15:
                view, k = name.split("-")
                cells.setdefault(f"{i + 1}-{k}", {})[view] = decoded[ref]
                tokens[view] += len(batch[i])
                lengths.setdefault(f"{i + 1}-{k}", {})[view] = len(batch[i])
            else:
                orig = g["trials"][col]
                assert (
                    t["width"] == orig["width"]
                    and t["mask_sha256"] == orig["mask_sha256"]
                )
                if answers[ref] != answers[orig["original"][i]]:
                    missed.append([1, i + 1, NAMES[col]])
    assert used == set(range(len(answers)))
    return cells, dict(tokens), missed, lengths


def check_scores(cells, keys, result):
    methods = VIEWS + ["joined"]
    rows = {}
    both = {}
    joined = {
        ("YES", "YES"): "YES",
        ("NO", "NO"): "NO",
        ("YES", "NO"): "UNKNOWN",
        ("NO", "YES"): "UNKNOWN",
    }
    for i, truth in keys.items():
        labels = cells[i].copy()
        singles = (labels["first"], labels["second"])
        labels["joined"] = joined.get(singles, "abstain")
        both[i] = singles == (truth["first"], truth["second"])
        rows[i] = {
            "labels": labels,
            "keys": truth,
            "singles": "both"
            if both[i]
            else "wrong"
            if set(singles) <= LABELS
            else "unscored",
            "direct": "correct"
            if labels["pair"] == truth["pair"]
            else "wrong"
            if labels["pair"] in LABELS
            else "unscored",
        }
    assert rows == result["items"]
    for field in ("matrix", "no"):
        counts = Counter(
            (r["direct"], r["singles"])
            for r in rows.values()
            if field == "matrix" or r["keys"]["pair"] == "NO"
        )
        assert result[field] == {
            s: {p: counts[s, p] for p in ("both", "wrong", "unscored")}
            for s in ("correct", "wrong", "unscored")
        }
    right = {
        v: {i for i in rows if rows[i]["labels"][v] == keys[i][v]} for v in methods
    }
    by_claim = {
        v: Counter(int(i.split("-")[0]) for i in correct)
        for v, correct in right.items()
    }
    for v in methods:
        for t in LABELS:
            counts = Counter(rows[i]["labels"][v] for i in rows if keys[i][v] == t)
            assert result["totals"][v][t] == {
                "correct": counts[t],
                "wrong": sum(counts[x] for x in LABELS - {t}),
                "unscored": sum(counts[x] for x in counts.keys() - LABELS),
            }
    for v in ("reverse", "code", "joined"):
        c = result["changes"][v]
        assert c["gains"] == [i for i in rows if i in right[v] - right["pair"]]
        assert c["losses"] == [i for i in rows if i in right["pair"] - right[v]]
        assert c["flips"] == [
            i
            for i, r in rows.items()
            if r["labels"]["pair"] != r["labels"][v]
            and {r["labels"]["pair"], r["labels"][v]} <= LABELS
        ]
        for kind, op in [
            ("improved", int.__gt__),
            ("harmed", int.__lt__),
            ("tied", int.__eq__),
        ]:
            assert c[kind] == [
                n for n in range(1, 19) if op(by_claim[v][n], by_claim["pair"][n])
            ]
    missed = [
        i
        for i in rows
        if both[i] and i not in right["pair"] and cells[i]["pair"] in LABELS
    ]
    twice = [
        i for i in missed if i not in right["reverse"] and cells[i]["reverse"] in LABELS
    ]
    assert result["events"] == {
        "miss": missed,
        "both_orders": twice,
        "fixed": [i for i in missed if i in right["reverse"]],
        "missing_reverse": [i for i in missed if cells[i]["reverse"] not in LABELS],
        "lucky": [
            i for i in rows if i in right["joined"] - right["first"] - right["second"]
        ],
    }
    return {i: (cells[i]["pair"], cells[i]["reverse"]) for i in twice}


def check_follow(cells, keys, lengths, run):
    for view, first, second in [
        ("pair", "first", "second"),
        ("reverse", "second", "first"),
    ]:
        result = run["follow"][view]
        labels = {}
        tokens = calls = 0
        for i in keys:
            reply = cells[i]
            used = [view]
            if reply[view] == "UNKNOWN":
                used.append(first)
                if reply[first] in {"YES", "NO"}:
                    used.append(second)
            labels[i] = (
                reply[first]
                if len(used) == 3 and reply[first] == reply[second]
                else reply[view]
            )
            tokens += sum(lengths[i][v] for v in used)
            calls += len(used)
        changed = [i for i in keys if labels[i] != cells[i][view]]
        before = {i for i in keys if cells[i][view] == keys[i]["pair"]}
        after = {i for i in keys if labels[i] == keys[i]["pair"]}
        assert (
            result["labels"] == labels
            and result["calls"] == calls
            and result["tokens"] == tokens
        )
        assert result["correct"] == len(after) and result["flips"] == changed
        assert result["new_errors"] == [i for i in changed if i not in after]
        assert result["gains"] == [i for i in keys if i in after - before]
        assert result["losses"] == [i for i in keys if i in before - after]
        for kind, op in [
            ("improved", int.__gt__),
            ("harmed", int.__lt__),
            ("tied", int.__eq__),
        ]:
            claims = []
            for n in range(1, 19):
                group = {f"{n}-{k}" for k in "ABC"}
                if op(len(after & group), len(before & group)):
                    claims.append(n)
            assert result[kind] == claims


def decision(runs):
    common = []
    passes = []
    for group in (("cpu", "gpu"), ("small",)):
        tests = [runs[h]["follow"][v] for h in group for v in ["pair", "reverse"]]
        clean = all(runs[h]["stable"] for h in group)
        hits = set.intersection(*(set(t["gains"]) for t in tests)) if clean else set()
        if len(group) == 2:
            common = sorted(hits)
        passes.append(
            bool(hits)
            and all(
                t["new_errors"] == [] and len(t["improved"]) > len(t["harmed"])
                for t in tests
            )
        )
    return {"shared_gains": common, "4b": passes[0], "small": passes[1]}


def check_serial(host, data):
    """Check the selected calls and compare their tokens with the original batch."""
    keys = questions(True)
    batch = load(host + ".json", True)
    table = load("pieces.json", True)
    assert {k: v for k, v in data.items() if k != "records"} == {
        "format": "apostate-ask-pair/1",
        "cases": PINS[1][0],
        "model": batch["model"],
        "system": batch["system"],
        "settings": {**batch["settings"], "batch_size": 1},
    }
    assert set(data["records"]) == set(keys)
    g = batch["groups"][0]
    changes = []
    counts = Counter()
    for ident, row in data["records"].items():
        n, k = ident.split("-")
        idx = int(n) - 1
        choices = {}
        needed = ["pair"]
        for call in row["calls"]:
            view = call["view"]
            assert len(choices) < len(needed) and view == needed[len(choices)]
            name = view + "-" + k
            ids = g[name][idx]
            assert call["input"] == digest(ids) and call["tokens"] == len(ids)
            counts["calls"] += 1
            counts["tokens"] += len(ids)
            choices[view] = decode(call["reply"], table)
            ref = g["trials"][NAMES.index(name)]["original"][idx]
            if batch["answers"][ref] != call["reply"]:
                changes.append((ident, view))
            if view == "pair" and choices[view] == "UNKNOWN":
                needed.append("first")
            if view == "first" and choices[view] in ("YES", "NO"):
                needed.append("second")
        assert list(choices) == needed
        direct = choices["pair"]
        final = (
            choices["second"]
            if "second" in choices and choices["first"] == choices["second"]
            else direct
        )
        assert row["answer"] == final
        counts["pair"] += direct == keys[ident]["pair"]
        counts["follow"] += final == keys[ident]["pair"]
        counts["errors"] += direct != final and final != keys[ident]["pair"]
    return dict(counts), changes


def verify(report, holdout=False):
    keys = questions(holdout)
    runs = report["hosts"]
    assert set(runs) == set(HOSTS)
    table = load("pieces.json", holdout)
    shared = []
    for h in HOSTS:
        cells, tokens, missed, lengths = records(h, table, holdout)
        check_follow(cells, keys, lengths, runs[h])
        assert runs[h]["tokens"] == tokens and runs[h]["misses"] == missed
        assert runs[h]["stable"] is (not missed)
        events = check_scores(cells, keys, runs[h])
        shared.append(None if missed else events)
    cpu, gpu, small = shared
    expected = (
        None
        if cpu is None or gpu is None
        else {
            k: None if small is None else small.get(k) == v
            for k, v in cpu.items()
            if gpu.get(k) == v
        }
    )
    assert report["shared"] == expected
    assert report["decision"] == (decision(runs) if holdout else None)
    if holdout:
        for host in ("cpu", "small"):
            counts, diff = check_serial(host, load("serial-" + host + ".json", True))
            print("Individual calls", host, counts, "Different replies", diff)
    print(
        "Verified 54 pairs, 270 prompts, 1,620 replies including 810 repeats, token counts and all comparisons."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    if sys.argv[1:] not in ([], ["--holdout"]):
        raise SystemExit("Pass --holdout for the fresh set.")
    verify(json.load(sys.stdin), bool(sys.argv[1:]))
