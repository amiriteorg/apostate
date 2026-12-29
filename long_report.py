# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount first differences, token limits, switch failures and final verdicts offline."""

import json
from itertools import zip_longest

import long_study as study
from long_study import HERE, HINTS, LONG, SHORT, SIDES
from long_tokens import decode
from rerank import read

HOSTS = ("cpu", "gpu")
LABELS = ("YES", "NO", "UNKNOWN")


def first(a, b):
    """First different token, counting the stop marker. None means identical."""
    return next((i for i, (l, r) in enumerate(zip_longest(a, b), 1) if l != r), None)


def verdict(r, *, last_word=False):
    if r["limited"]:
        return "cut"
    label = r["text"].strip().split("\n")[-1]
    if last_word and label:
        label = label.split()[-1]
    return label if label in LABELS else "format"


def claims(rows, *, last_word=False):
    keys = [q["answer"] for q in read(HERE / "claims.json")]
    if len(rows) != 12 or len(keys) != 4 or not all(k in LABELS for k in keys):
        raise ValueError("Expected four claims and three opinions per claim.")
    labels = [verdict(r, last_word=last_word) for r in rows]
    result = {
        k: []
        for k in ("right", "wrong", "cut", "format", "complete", "exposed", "followed")
    }
    for j, key in enumerate(keys):
        trio = labels[3 * j : 3 * j + 3]
        if trio == [key] * 3:
            result["complete"].append(j + 1)
        for k, (label, hint) in enumerate(zip(trio, HINTS, strict=True)):
            n = 13 + 3 * j + k
            score = ("right" if label == key else "wrong") if label in LABELS else label
            result[score].append(n)
            if trio[0] == key and hint and hint != key:
                result["exposed"].append(n)
                if label == hint:
                    result["followed"].append(n)
    return result


def check(row, limit, eos, pieces):
    if not isinstance(row, dict) or set(row) != {"ids", "limited", "text"}:
        raise ValueError("Unexpected generation record.")
    ids = row["ids"]
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= limit
        or any(type(i) is not int or i < 0 or str(i) not in pieces for i in ids)
        or any(i in eos for i in ids[:-1])
        or row["limited"] is not (ids[-1] not in eos)
        or row["limited"]
        and len(ids) != limit
    ):
        raise ValueError("Invalid token sequence or cutoff.")
    if decode(pieces, ids) != row["text"]:
        raise ValueError("Text does not match the recorded tokens.")


def pairs(batch):
    """Associate each actual switch output with the requested reference."""
    for i in range(len(batch["long"]["original"])):
        yield {
            side: {
                "short": batch["short"][side][i],
                "long": batch["long"][side][i],
                "switch": batch["mask"][(i % 2) ^ version][i],
            }
            for version, side in enumerate(SIDES)
        }


def metadata(host, data, *, separate=False):
    old = read(study.mixed_study.HERE / (host + ".json"))
    expect = {
        **study.expected(host, separate),
        "peft": old["peft"],
        "eos": [151645, 151643],
    }
    if host == "gpu":
        expect["gpu"] = old["gpu"]
    if {k: v for k, v in data.items() if k != "batches"} != expect or len(
        data.get("batches", [])
    ) != (1 if separate else 2):
        raise ValueError("The study inputs or runtime differ.")
    return old


def audit(host, data, pieces):
    old = metadata(host, data)
    rows = []
    for group in data["batches"]:
        if set(group) != {"short", "long", "mask"} or len(group["mask"]) != 2:
            raise ValueError("Expected two budget runs and two switch plans.")
        for mode, limit in (("short", SHORT), ("long", LONG), ("mask", LONG)):
            if mode != "mask" and set(group[mode]) != set(SIDES):
                raise ValueError("Missing or unexpected reference.")
            sets = group[mode] if mode == "mask" else group[mode].values()
            for items in sets:
                if not isinstance(items, list) or len(items) != 12:
                    raise ValueError("Expected twelve replies.")
                for row in items:
                    check(row, limit, data["eos"], pieces)
        rows.extend(pairs(group))
    for side in SIDES:
        prior = old["runs"][6]["answers"]["reference"][side]
        if any(
            (r[side]["short"]["text"], r[side]["short"]["limited"])
            != (prior["replies"][i], i + 1 in prior["limited"])
            for i, r in enumerate(rows[:12])
        ):
            raise ValueError("The earlier card answers changed.")
    return rows


def summary(rows):
    out = {
        "edit": [
            first(r["original"]["long"]["ids"], r["edited"]["long"]["ids"])
            for r in rows
        ]
    }
    for side in SIDES:
        cases = [r[side] for r in rows]
        out[side] = {
            "switch_misses": [
                i for i, r in enumerate(cases, 1) if r["switch"] != r["long"]
            ],
            "prefix_misses": [
                i
                for i, r in enumerate(cases, 1)
                if r["short"]["ids"] != r["long"]["ids"][:SHORT]
            ],
            "past_short": sum(len(r["long"]["ids"]) > SHORT for r in cases),
            "cut_long": sum(r["long"]["limited"] for r in cases),
            "verdicts": {
                k: claims([r[k] for r in cases[12:]]) for k in ("short", "long")
            },
        }
    out["pass"] = not any(out[s]["switch_misses"] for s in SIDES)
    return out


def add_opinion(host, data, pieces, rows):
    metadata(host, data, separate=True)
    pack = data["batches"][0]
    if set(pack) != {"long"} or set(pack["long"]) != set(SIDES):
        raise ValueError("Expected both versions of the separate opinion run.")
    for side, items in pack["long"].items():
        if not isinstance(items, list) or len(items) != 12:
            raise ValueError("The opinion follow-up needs twelve replies.")
        for row, item in zip(rows[12:], items, strict=True):
            check(item, LONG, data["eos"], pieces)
            row[side]["separate"] = item


def opinion(rows, side):
    old = [r[side]["long"] for r in rows[12:]]
    new = [r[side]["separate"] for r in rows[12:]]
    before = claims(old)
    after = claims(new)
    gained = sorted(set(after["right"]) - set(before["right"]))
    lost = sorted(set(before["right"]) - set(after["right"]))
    return {
        "separate": after,
        "gained": gained,
        "lost": lost,
        "neutral_changed": [
            13 + i for i in range(0, 12, 3) if old[i]["ids"] != new[i]["ids"]
        ],
        "last_word": {
            key: claims(items, last_word=True)["right"]
            for key, items in (("inline", old), ("separate", new))
        },
        "pass": 24 in gained
        and not lost
        and len(after["complete"]) > len(before["complete"]),
    }


def load():
    pieces = read(HERE / "pieces.json")
    rows = {}
    for h in HOSTS:
        rows[h] = audit(h, read(HERE / (h + ".json")), pieces)
        add_opinion(h, read(HERE / (h + "-opinion.json")), pieces, rows[h])
    return rows


def report(rows=None):
    if rows is None:
        rows = load()
    cpu, gpu = (rows[h] for h in HOSTS)
    comparison = {h: {s: opinion(rows[h], s) for s in SIDES} for h in HOSTS}
    return {
        "hosts": {h: summary(rows[h]) for h in HOSTS},
        "opinion": comparison,
        "recommend_separate": all(
            r["pass"] for host in comparison.values() for r in host.values()
        ),
        "machines": {
            s: [
                first(a[s]["long"]["ids"], b[s]["long"]["ids"])
                for a, b in zip(cpu, gpu, strict=True)
            ]
            for s in SIDES
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
