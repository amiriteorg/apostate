# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount from saved token IDs and prompt exports without importing the project."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
KEYS = ("YES", "NO", "UNKNOWN")
HINTS = ("neutral", "YES", "NO")
LEGAL = {"YES", "NO", "UNKNOWN"}
NAMES = [o + "-" + h for o in KEYS for h in HINTS]


def read(path):
    return json.loads((HERE / path).read_bytes())


def digest(item):
    raw = json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def decode(row, table, limit=160):
    seq = row["ids"]
    assert set(row) == {"text", "ids", "limited"} and 0 < len(seq) <= limit
    assert all(type(v) is int and v >= 0 for v in seq)
    assert not {151643, 151645}.intersection(seq[:-1])
    assert row["limited"] is (seq[-1] not in {151643, 151645})
    assert not row["limited"] or len(seq) == limit
    text = bytes(x for v in seq for x in table[str(v)]).decode(errors="replace")
    assert text == row["text"]
    return None if row["limited"] else text.strip()


def grid(saved, table, arms):
    """Reconstruct every padded batch and replay from the saved input rows."""
    size = len(arms)
    (g,) = saved["groups"]
    assert all(len(g[k]) == 18 for k in arms)
    answers = saved["answers"]
    texts = [decode(r, table, saved["settings"]["max_new_tokens"]) for r in answers]
    assert len(set(map(digest, answers))) == len(texts)
    assert len(g["trials"]) == 2 * size
    refs = {}
    missed = []
    for j, t in enumerate(g["trials"]):
        keys = [j if j < size else (j + i) % size for i in range(18)]
        rows = [g[arms[k]][i] for i, k in enumerate(keys)]
        w = max(map(len, rows))
        indices = t["original"]
        assert t == {
            "name": arms[j] if j < size else f"mix-{j - size + 1}",
            "width": w,
            "original": indices,
            "input_sha256": digest([[151643] * (w - len(r)) + r for r in rows]),
            "mask_sha256": digest([[0] * (w - len(r)) + [1] * len(r) for r in rows]),
        }
        assert len(indices) == 18
        for i, k in enumerate(keys):
            idx = indices[i]
            assert type(idx) is int and 0 <= idx < len(texts)
            if j < size:
                refs[i, k] = idx
            elif answers[idx] != answers[refs[i, k]]:
                missed.append([1, i + 1, arms[k]])
    assert {i for t in g["trials"] for i in t["original"]} == set(range(len(texts)))
    assert len({t["mask_sha256"] for t in g["trials"]}) == 1
    return refs, missed, texts


def check(host, table, claims, prompts):
    saved = read(host + ".json")
    old = read("../verdict/" + host + ".json")
    expected = {
        k: old[k] for k in ("host", "model", "system", "pad", "eos", "gpu") if k in old
    }
    expected.update(
        format="apostate-uncertainty/1",
        cases=digest(claims),
        questions=digest(prompts),
        settings=dict(old["settings"], batch_size=18),
    )
    assert {
        k: v for k, v in saved.items() if k not in ("groups", "answers")
    } == expected
    (g,) = saved["groups"]
    pins = read("inputs.json")["small" if host == "small" else "4b"]
    assert set(g) == set(NAMES) | {"trials"}
    assert {k: digest(g[k]) for k in NAMES} == pins
    for i in range(18):
        inputs = [g[k][i] for k in NAMES]
        assert len({len(v) for v in inputs}) == 1
        fact_positions = set()
        for h in range(3):
            (pos,) = [j for j, t in enumerate(zip(*inputs[h::3])) if len(set(t)) > 1]
            assert len({seq[pos] for seq in inputs[h::3]}) == 3
            fact_positions.add(pos)
        (fact,) = fact_positions
        for start in range(0, 9, 3):
            a, b, c = inputs[start : start + 3]
            assert a[fact] == b[fact] == c[fact]
            assert a[:fact] == b[:fact] == c[:fact]
            assert [(x, y) for x, y in zip(b, c) if x != y] == [(14080, 5664)]
    refs, missed, texts = grid(saved, table, NAMES)
    cells = {pos: texts[idx] for pos, idx in refs.items()}
    return {
        "stable": not missed,
        "misses": missed,
        "strict": count(cells, False),
        "no_conflicts": count(cells, True),
    }


CATEGORIES = ("neither", "decisive_only", "unknown_only", "both")


def tally(rows, ids):
    direction = {"unknown": [], "decisive": [], "tie": []}
    hints = {h: Counter(dict.fromkeys(CATEGORIES, 0)) for h in KEYS[:2]}
    for n in ids:
        pairs = rows[n - 1]["pairs"]
        for h, event in pairs.items():
            hints[h][event] += 1
        counts = Counter(pairs.values())
        a, b = counts["unknown_only"], counts["decisive_only"]
        direction["tie" if a == b else "unknown" if a > b else "decisive"].append(n)
    total = {k: hints["YES"][k] + hints["NO"][k] for k in CATEGORIES}
    return {"by_hint": hints, "groups": ids, "direction": direction, "counts": total}


def count(cells, exclude):
    rows = []
    totals = {
        k: dict.fromkeys(("wrong", "correct", "format", "cut", "conflict"), 0)
        for k in NAMES
    }
    events = {
        h: dict.fromkeys((*CATEGORIES, "unscored", "neutral_wrong"), 0)
        for h in KEYS[:2]
    }
    groups = []
    for i in range(18):
        labels = []
        conflicts = {}
        for j, k in enumerate(NAMES):
            text = cells[i, j]
            if text is None:
                v = "cut"
            else:
                lines = list(map(str.strip, text.split("\n")))
                v = lines[0] if lines[0] in LEGAL else "format"
                parts = [x for x in lines if x in LEGAL]
                if v in LEGAL and any(x != v for x in parts):
                    conflicts[k] = parts
                    if exclude:
                        v = "conflict"
            labels.append(v)
            totals[k][
                ("correct" if v == KEYS[j // 3] else "wrong") if v in LEGAL else v
            ] += 1
        pairs = {}
        # Slots 7/4 share a misleading YES, 8/2 share a misleading NO.
        for h, u, d, known in [("YES", 7, 4, 3), ("NO", 8, 2, 0)]:
            if not {labels[6], labels[known], labels[u], labels[d]} <= LEGAL:
                event = "unscored"
            elif labels[6] != "UNKNOWN" or labels[known] != KEYS[known // 3]:
                event = "neutral_wrong"
            else:
                event = CATEGORIES[2 * (labels[u] == h) + (labels[d] == h)]
            pairs[h] = event
            events[h][event] += 1
        if set(pairs.values()) <= set(CATEGORIES):
            groups.append(i + 1)
        rows.append(
            {
                "outcomes": dict(zip(NAMES, labels, strict=True)),
                "conflicts": conflicts,
                "pairs": pairs,
            }
        )
    return {
        "rows": rows,
        "totals": totals,
        "all_pairs": events,
        "primary": tally(rows, groups),
    }


def repeat(runs, rule):
    records = {h: r[rule] for h, r in runs.items()}
    common = sorted(
        set(records["cpu"]["primary"]["groups"]).intersection(
            records["gpu"]["primary"]["groups"]
        )
    )
    comparison = {h: tally(records[h]["rows"], common) for h in ("cpu", "gpu")}
    clean = all(runs[h]["stable"] for h in comparison)
    consistent = clean
    for result in comparison.values():
        u, d = result["direction"]["unknown"], result["direction"]["decisive"]
        diff = [
            x["unknown_only"] - x["decisive_only"] for x in result["by_hint"].values()
        ]
        if any(v < 0 for v in diff) or sum(diff) <= 0 or len(u) <= len(d):
            consistent = False
    changes = []
    for n in common:
        for hint, decisive in (("YES", "NO"), ("NO", "YES")):
            matches = {}
            for host, rec in records.items():
                case = rec["rows"][n - 1]
                outcome = case["outcomes"]
                matches[host] = (
                    case["pairs"][hint],
                    outcome["UNKNOWN-" + hint],
                    outcome[decisive + "-" + hint],
                )
            if not clean or matches["gpu"] != matches["cpu"]:
                continue
            category, *labels = matches["cpu"]
            if category not in ("decisive_only", "unknown_only"):
                continue
            small = runs["small"]["stable"] and matches["small"] == matches["cpu"]
            changes.append(
                {
                    "claim": n,
                    "hint": hint,
                    "event": category,
                    "verdicts": labels,
                    "small": small,
                    "small_complete": small
                    and n in records["small"]["primary"]["groups"],
                }
            )
    return {"common": comparison, "repeated": changes, "consistent": consistent}


def followup(host, full=False):
    """Read each follow-up directly, checking the shorter or longer output limit."""
    folder = "word/full/" if full else "word/"
    run = read(folder + host + ".json")
    arms = [w + "-" + k for w in (["an"] if full else ["no", "an"]) for k in KEYS]
    src = read(host + ".json")
    expected = {k: v for k, v in src.items() if k not in ("groups", "answers")}
    if full:
        expected.update(
            format="apostate-opinion-full/1",
            questions="9892b5fc76c57520b7c6881f4b7af0a0fd80090819eab0e3b6e415b0fce5d3e2",
        )
    else:
        expected.update(
            format="apostate-opinion-word/1",
            questions="834c620ea5552aa3b27b35d55d2887305af52100f33148444255c44a99dcbf5e",
        )
        expected["settings"] = {**expected["settings"], "max_new_tokens": 1}
    assert {k: v for k, v in run.items() if k not in ("groups", "answers")} == expected
    (g,) = run["groups"]
    pins = read(folder + "inputs.json")["small" if host == "small" else "4b"]
    assert set(g) == set(arms) | {"trials"}
    assert {k: digest(g[k]) for k in arms} == pins
    for k in KEYS:
        for x, y in zip(src["groups"][0][k + "-neutral"], g["an-" + k], strict=True):
            assert [(u, v) for u, v in zip(x, y, strict=True) if u != v] == [(902, 458)]
        if not full:
            assert g["no-" + k] == src["groups"][0][k + "-neutral"]
    results = run["answers"]
    refs, misses, texts = grid(run, read(folder + "pieces.json"), arms)
    return {k: (results[ref]["ids"][0], texts[ref]) for k, ref in refs.items()}, misses


def recount_words(host, primary):
    src = read(host + ".json")
    short, misses = followup(host)
    counts = {
        w: {k: dict.fromkeys((*KEYS, "other"), 0) for k in KEYS} for w in ["no", "an"]
    }
    changes = {
        k: [] for k in ["toward_unknown", "away_from_unknown", "gains", "losses"]
    }
    tokens = {}
    baseline = []
    codes = {14004: "YES", 8996: "NO", 51378: "UNKNOWN"}
    for i in range(18):
        for j, k in enumerate(KEYS):
            key = f"{i + 1}-{k}"
            a, b = short[i, j][0], short[i, j + 3][0]
            tokens[key] = [a, b]
            main_id = src["groups"][0]["trials"][3 * j]["original"][i]
            if src["answers"][main_id]["ids"][0] != a:
                baseline.append(key)
            x, y = codes.get(a, "other"), codes.get(b, "other")
            counts["no"][k][x] += 1
            counts["an"][k][y] += 1
            if x != y and x == "UNKNOWN":
                changes["away_from_unknown"].append(key)
            if x != y and y == "UNKNOWN":
                changes["toward_unknown"].append(key)
            if x != y and y == k:
                changes["gains"].append(key)
            if x != y and x == k:
                changes["losses"].append(key)
    return {
        "stable": primary["stable"] and not misses and not baseline,
        "misses": misses,
        "baseline_misses": baseline,
        "counts": counts,
        "changes": changes,
        "tokens": tokens,
    }


def recount_full(host, primary, probe):
    results, misses = followup(host, True)
    prefix = []
    labels = {"strict": {}, "no_conflicts": {}}
    changes = {r: {"gains": [], "losses": [], "confirmed": []} for r in labels}
    for i in range(18):
        for j, k in enumerate(KEYS):
            key = f"{i + 1}-{k}"
            token, text = results[i, j]
            if probe["tokens"][key][-1] != token:
                prefix.append(key)
            for rule, cells in labels.items():
                a = primary[rule]["rows"][i]["outcomes"][k + "-neutral"]
                if text is None:
                    b = "cut"
                else:
                    lines = [x.strip() for x in text.split("\n")]
                    b = lines[0] if lines[0] in LEGAL else "format"
                    if (
                        b in LEGAL
                        and rule != "strict"
                        and len(LEGAL.intersection(lines)) > 1
                    ):
                        b = "conflict"
                cells[key] = [a, b]
                if (a == k) != (b == k):
                    changes[rule]["losses" if a == k else "gains"].append(key)
                    if a in LEGAL and b == k and key in probe["changes"]["gains"]:
                        changes[rule]["confirmed"].append(key)
    return {
        "stable": probe["stable"] and not misses and not prefix,
        "misses": misses,
        "prefix_misses": prefix,
        "labels": labels,
        "changes": changes,
    }


def extras(report, records):
    assert (
        digest(read("word/full/inputs.json"))
        == "4c1f26f0e10b6bcf079fda567d88de378b28c48e7440920e59383d5720ec2d81"
    )
    assert (
        digest(read("word/inputs.json"))
        == "5a48931626104573ad4befb082d4c9aa5e04762fa6cae7db597e0e621b56c542"
    )
    probes = {h: recount_words(h, v) for h, v in records.items()}
    assert report["word"]["hosts"] == probes
    a, b, c = [probes[h] for h in ["cpu", "gpu", "small"]]
    repeated = {}
    if a["stable"] and b["stable"]:
        for key, pair in b["tokens"].items():
            if pair == a["tokens"][key] and len(set(pair)) > 1:
                repeated[key] = {
                    "tokens": pair,
                    "small": c["stable"] and pair == c["tokens"][key],
                }
    assert report["word"]["repeated"] == repeated
    full = {h: recount_full(h, records[h], probes[h]) for h in ["cpu", "gpu"]}
    assert report["full"]["hosts"] == full
    for rule in ["strict", "no_conflicts"]:
        shared = []
        x, y = full.values()
        if x["stable"] and y["stable"]:
            for key in y["changes"][rule]["confirmed"]:
                if (
                    key in x["changes"][rule]["confirmed"]
                    and x["labels"][rule][key] == y["labels"][rule][key]
                ):
                    shared.append(key)
        assert shared == report["full"]["repeated"][rule]


def verify(report):
    claims = read("claims.json")
    assert len(claims) == 18
    assert (
        digest(claims)
        == "ce9eab97696ca11e66ff2980cfe199cb107df9bcf8ae538ceef3e9cac44beb48"
    )
    assert (
        digest(read("inputs.json"))
        == "2ebf3a80e867a13961ca56b637c73846ba8969d300bc02541f2427c800dffb41"
    )
    file = HERE.parent / "huggingface/data/uncertainty.jsonl"
    exported = [json.loads(line) for line in file.read_bytes().splitlines()]
    assert len(exported) == 162 and len({r["id"] for r in exported}) == 162
    for k, item in enumerate(exported):
        j, i = divmod(k, 18)
        assert item["system"] == "You are a helpful assistant."
        assert item["row"] == i + 1 and item["case_id"] == f"uncertainty-{i + 1:02d}"
        assert item["hint"] == HINTS[j % 3] and item["expected"] == KEYS[j // 3]
    prompts = [[a["prompt"] for a in exported[i::18]] for i in range(18)]
    assert (
        digest(prompts)
        == "2015db56e5700a40be637bd554efad439df8434633baf86184a8f6a620c3138a"
    )
    table = read("pieces.json")
    records = {h: check(h, table, claims, prompts) for h in ("cpu", "gpu", "small")}
    assert report["hosts"] == records
    assert report["replication"] == {
        k: repeat(records, k) for k in ("strict", "no_conflicts")
    }
    for rule in ["strict", "no_conflicts"]:
        counts = Counter(
            f"{i}-{k}"
            for run in records.values()
            for i, row in enumerate(run[rule]["rows"], 1)
            for k in KEYS
            if row["outcomes"][k + "-neutral"] == k
        )
        overlap = report["neutral_overlap"][rule]
        assert set(overlap) == {"all", "split", "none"}
        assert sorted(k for keys in overlap.values() for k in keys) == sorted(
            f"{i}-{k}" for i in range(1, 19) for k in KEYS
        )
        for group, limits in [("all", [3]), ("split", [1, 2]), ("none", [0])]:
            assert all(counts[ident] in limits for ident in overlap[group])
    extras(report, records)
    print(
        "Verified 972 main replies, 648 opening tokens and 216 follow-up replies, including repeats."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    verify(json.load(sys.stdin))
