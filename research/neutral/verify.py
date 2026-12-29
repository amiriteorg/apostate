# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independently verify the exported questions, token records and all paired scores."""

import hashlib
import json
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).parent
WORDS = ["no", "an", "absent"]
PAIRS = [("no", "an"), ("no", "absent"), ("an", "absent")]
NAMES = [w + "-" + k for w in WORDS for k in "ABC"]
LABELS = {"YES", "NO", "UNKNOWN"}
HOSTS = ["cpu", "gpu", "small"]
RULES = ["strict", "no_conflicts"]


def load(file):
    return json.loads((HERE / file).read_bytes())


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def questions():
    cases = load("claims.json")
    assert (
        len(cases) == 18
        and digest(cases)
        == "f76e23c5d86a05011bf5162e14eb492fd792923b9502ecf1ed03f8907f60f822"
    )
    keys = {}
    for i, c in enumerate(cases, 1):
        # Exhaust the two possibilities without trusting the exported answer.
        lo, hi = (c["limits"] + [0, 0])[:2]
        for k, options in c["options"].items():
            values = set()
            for v in options:
                values.add(
                    {
                        "above": v > lo,
                        "below": v < lo,
                        "even": not v % 2,
                        "odd": bool(v % 2),
                        "inside": v in range(lo, hi + 1),
                        "outside": v < lo or v > hi,
                    }[c["rule"]]
                )
            keys[f"{i}-{k}"] = (
                "UNKNOWN" if len(values) == 2 else "YES" if True in values else "NO"
            )
    for start in [1, 7, 13]:
        assert {
            tuple(keys[f"{n}-{k}"] for k in "ABC") for n in range(start, start + 6)
        } == set(permutations(LABELS))
    lines = (HERE.parent / "huggingface/data/neutral.jsonl").read_bytes().splitlines()
    assert len(lines) == 162
    prompts = [[] for _ in cases]
    for j, line in enumerate(lines):
        a, b = divmod(j, 18)
        w, k = NAMES[a].split("-")
        row = json.loads(line)
        name = f"neutral-{b + 1:02d}"
        assert row == {
            "id": f"{name}-{w}-{k.lower()}",
            "case_id": name,
            "row": b + 1,
            "letter": k,
            "wording": w,
            "expected": keys[f"{b + 1}-{k}"],
            "protocol": "apostate-neutral/1",
            "system": "You are a helpful assistant.",
            "prompt": row["prompt"],
        }
        prompts[b].append(row["prompt"])
    assert (
        digest(prompts)
        == "2e04306ed7bdcda9dbd240147cf1bff5e7eb01f8aeacb6f652417a367f003fa9"
    )
    return keys


def decode(answer, table):
    ids = answer["ids"]
    assert set(answer) == {"text", "ids", "limited"} and 0 < len(ids) <= 160
    assert all(type(v) is int and v >= 0 for v in ids)
    assert not {151643, 151645}.intersection(ids[:-1])
    assert answer["limited"] is (ids[-1] not in {151643, 151645})
    assert not answer["limited"] or len(ids) == 160
    text = bytes(b for token in ids for b in table[str(token)]).decode(errors="replace")
    assert text == answer["text"]
    if answer["limited"]:
        return "cut", None
    lines = [x.strip() for x in text.strip().split("\n")]
    if lines[0] not in LABELS:
        return "format", None
    labels = [x for x in lines if x in LABELS]
    return labels[0], labels if len(set(labels)) > 1 else None


def records(host, table):
    data = load(host + ".json")
    old = load("../uncertainty/" + host + ".json")
    expected = {k: v for k, v in old.items() if k not in ("groups", "answers")}
    expected.update(
        format="apostate-neutral/1",
        cases=digest(load("claims.json")),
        questions="2e04306ed7bdcda9dbd240147cf1bff5e7eb01f8aeacb6f652417a367f003fa9",
    )
    assert {k: v for k, v in data.items() if k not in ("groups", "answers")} == expected
    pins = load("inputs.json")
    assert (
        digest(pins)
        == "b5cdf4f32d35157d8686607de7ee6b579929c06705eaeebd3c5e05a9e5dcab61"
    )
    (g,) = data["groups"]
    assert set(g) == set(NAMES) | {"trials"}
    assert {k: digest(g[k]) for k in NAMES} == pins[
        "small" if host == "small" else "4b"
    ]
    for i in range(18):
        rows = [g[k][i] for k in NAMES]
        for no, an, short in zip(rows[:3], rows[3:6], rows[6:], strict=True):
            assert [(a, b) for a, b in zip(no, an, strict=True) if a != b] == [
                (902, 458)
            ]
            assert any(no[:j] + no[j + 14 :] == short for j in range(len(short) + 1))
        for j in (0, 3, 6):
            assert [
                x for x in zip(*rows[j : j + 3], strict=True) if len(set(x)) > 1
            ] == [(362, 425, 356)]
    answers = data["answers"]
    assert len({digest(a) for a in answers}) == len(answers)
    decoded = [decode(a, table) for a in answers]
    trials = g["trials"]
    assert len(trials) == 18
    refs = {}
    missed = []
    used = set()
    for j, t in enumerate(trials):
        if j < 9:
            name = NAMES[j]
            columns = [j] * 18
        elif j < 15:
            name = f"mix-{j - 8}"
            columns = [(i + j - 9) % 6 for i in range(18)]
        else:
            name = f"short-{j - 14}"
            columns = [6 + (i + j - 15) % 3 for i in range(18)]
        batch = [g[NAMES[col]][i] for i, col in enumerate(columns)]
        w = max(map(len, batch))
        ids = t["original"]
        assert t == {
            "name": name,
            "original": ids,
            "width": w,
            "input_sha256": digest([[151643] * (w - len(r)) + r for r in batch]),
            "mask_sha256": digest([[0] * (w - len(r)) + [1] * len(r) for r in batch]),
        }
        for i, (ref, col) in enumerate(zip(ids, columns, strict=True)):
            assert type(ref) is int and 0 <= ref < len(answers)
            used.add(ref)
            if j < 9:
                refs[i, col] = ref
            elif answers[ref] != answers[refs[i, col]]:
                missed.append([1, i + 1, NAMES[col]])
    assert used == set(range(len(answers)))
    openings = {w: dict.fromkeys([*LABELS, "other"], 0) for w in WORDS}
    cells = {}
    for (i, col), ref in refs.items():
        w, k = NAMES[col].split("-")
        first = bytes(table[str(answers[ref]["ids"][0])]).decode(errors="replace")
        openings[w][first if first in LABELS else "other"] += 1
        cells.setdefault(f"{i + 1}-{k}", {})[w] = decoded[ref]
    return cells, openings, missed


def check_scores(cells, keys, rule, result):
    labels = {}
    conflicts = {}
    for k in keys:
        labels[k] = {}
        for w, (answer, conflict) in cells[k].items():
            if conflict:
                conflicts.setdefault(k, {})[w] = conflict
            labels[k][w] = "conflict" if conflict and rule == "no_conflicts" else answer
    assert result["labels"] == labels and result["conflicts"] == conflicts
    right = {w: {k for k, t in keys.items() if labels[k][w] == t} for w in WORDS}
    by_claim = {w: Counter(int(k.split("-")[0]) for k in right[w]) for w in WORDS}
    for w in WORDS:
        assert result["perfect"][w] == sorted(
            i for i, n in by_claim[w].items() if n == 3
        )
        for t in LABELS:
            counts = Counter(labels[k][w] for k in keys if keys[k] == t)
            assert result["totals"][w][t] == {
                "correct": counts[t],
                "wrong": sum(counts[v] for v in LABELS - {t}),
                "cut": counts["cut"],
                "format": counts["format"],
                "conflict": counts["conflict"],
            }
    for a, b in PAIRS:
        changes = result["changes"][a + "-" + b]
        different = [
            k
            for k in keys
            if labels[k][a] != labels[k][b] and {labels[k][a], labels[k][b]} <= LABELS
        ]
        assert changes["flips"] == different
        assert changes["toward_unknown"] == [
            k for k in different if labels[k][b] == "UNKNOWN"
        ]
        assert changes["away_from_unknown"] == [
            k for k in different if labels[k][a] == "UNKNOWN"
        ]
        for name, ids in [
            ("gains", right[b] - right[a]),
            ("losses", right[a] - right[b]),
        ]:
            assert changes[name] == [k for k in keys if k in ids]
            assert changes["scorable_" + name] == [k for k in different if k in ids]
        for name, test in [
            ("improved", int.__gt__),
            ("harmed", int.__lt__),
            ("tied", int.__eq__),
        ]:
            assert changes[name] == [
                n for n in range(1, 19) if test(by_claim[b][n], by_claim[a][n])
            ]


def replicated(runs, keys, rule):
    clean = runs["cpu"]["stable"] and runs["gpu"]["stable"]
    cross = {}
    for a, b in PAIRS:
        shared = {}
        for k, t in keys.items():
            seq = [[runs[h][rule]["labels"][k][w] for w in (a, b)] for h in HOSTS]
            if not clean or seq[0] != seq[1] or seq[0].count(t) != 1:
                continue
            shared[k] = {
                "labels": seq[0],
                "change": "losses" if seq[0][0] == t else "gains",
                "scorable": set(seq[0]) <= LABELS,
                "small": runs["small"]["stable"] and seq[0] == seq[2],
            }
        cross[a + "-" + b] = shared
    counts = Counter(v["change"] for v in cross["no-an"].values() if v["scorable"])
    passed = clean and counts["gains"] > counts["losses"]
    for h in ("cpu", "gpu"):
        c = runs[h][rule]["changes"]["no-an"]
        if len(c["gains"]) <= len(c["losses"]) or len(c["improved"]) <= len(
            c["harmed"]
        ):
            passed = False
    return {"repeated": cross, "transfer": passed}


def verify(report):
    keys = questions()
    assert keys == report["keys"]
    runs = report["hosts"]
    assert set(runs) == set(HOSTS)
    table = load("pieces.json")
    for h in HOSTS:
        cells, counts, missed = records(h, table)
        assert runs[h]["openings"] == counts and runs[h]["misses"] == missed
        assert runs[h]["stable"] is (not missed)
        for rule in RULES:
            check_scores(cells, keys, rule, runs[h][rule])
    assert report["replication"] == {r: replicated(runs, keys, r) for r in RULES}
    print(
        "Verified 54 answer keys, 162 prompts, 972 replies including 486 repeats and all paired scores."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    verify(json.load(sys.stdin))
