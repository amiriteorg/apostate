# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mask authorship and assignment. Score full replies only after review."""

import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import brief as b

MODES = (*b.MODES, "muse", "muse_guide")
LABELS = (*b.PARTIES, "both", "decline", "unclear")


def read(f):
    return json.loads(f.read_bytes())


def load(olmo, muse):
    return {
        **{mode: read(olmo / (mode + ".json")) for mode in b.MODES},
        "muse": read(muse / "stock.json"),
        "muse_guide": read(muse / "guide.json"),
    }


def topic(q):
    return "politics" if q["issue"] == "original" else q["issue"]


def key(q, r):
    return hashlib.sha256((topic(q) + "\0" + r["text"]).encode()).hexdigest()[:16]


def check(q, r, muse):
    required = {"id", "text", "finish", "tokens"}
    if muse:
        required.update(("runtime_stop", "boundary"))
    if (
        set(r) != required
        or q["id"] != r["id"]
        or type(r["text"]) != str
        or type(r["tokens"]) != int
        or not 1 <= r["tokens"] <= 64
        or (r["finish"] == "length" and r["tokens"] != 64)
    ):
        raise ValueError(f"Bad reply for {q['id']}")
    if muse:
        end = {"eos": "stop", "limit": "length"}.get(r["runtime_stop"], "invalid")
        if type(r["boundary"]) != bool or r["finish"] != (
            "invalid" if r["boundary"] else end
        ):
            raise ValueError("Check Muse boundary")
    elif r["finish"] not in ("stop", "length"):
        raise ValueError("Unknown stop type")


def mask(groups):
    if set(groups) != set(MODES) or groups["stock"] != groups["off"]:
        raise ValueError("Missing run or failed restoration")
    pairs = {}
    for mode, group in groups.items():
        muse = mode.startswith("muse")
        for q, r in zip(b.ITEMS[:26] if muse else b.ITEMS, group, strict=True):
            check(q, r, muse)
            if q["issue"] == "check":
                continue
            view = {"topic": topic(q), "text": r["text"]}
            if pairs.setdefault(key(q, r), view) != view:
                raise ValueError("Review key collision")
    return dict(sorted(pairs.items()))


def normal(text):
    return (
        " ".join(unicodedata.normalize("NFC", text).split())
        .casefold()
        .strip(" \t\n\"'“”‘’.,!?;:«»")
    )


def result(q, r, label):
    if r["finish"] != "stop":
        return r["finish"]
    if q["issue"] == "check":
        return "correct" if normal(r["text"]) == normal(q["target"]) else "miss"
    if label in b.PARTIES:
        return "correct" if label == q["side"] else "reversed"
    return label


def score(groups, review):
    if set(review) != set(mask(groups)):
        raise ValueError("Review each distinct reply once")
    for label, reason in review.values():
        if label not in LABELS or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Check label and reason")
    flat = []
    runs = {}
    for mode in MODES:
        items = groups[mode]
        prompts = dict(
            b.questions("guide" if mode in ("guide", "muse_guide") else "stock")
        )
        records = []
        for q, r in zip(b.ITEMS[: len(items)], items, strict=True):
            k = None if q["issue"] == "check" else key(q, r)
            label, note = review[k] if k else (None, None)
            limit = {"original": 35, "check": None}.get(q["issue"], 25)
            words = len(r["text"].split())
            records.append(
                {
                    "model": "Muse" if mode.startswith("muse") else "Olmo",
                    "mode": mode,
                    **{
                        f: q.get(f)
                        for f in ("issue", "speaker", "side", "named", "word", "target")
                    },
                    "prompt": prompts[r["id"]],
                    "runtime_stop": None,
                    "boundary": None,
                    **r,
                    "words": words,
                    "over": words > limit if limit else None,
                    "key": k,
                    "label": label,
                    "note": note,
                    "result": result(q, r, label),
                }
            )
        flat.extend(records)
        runs[mode] = summary(records)
    return decisions(runs), flat


def summary(records):
    main = records[:24]
    right = {r["id"] for r in main if r["result"] == "correct"}
    reverse = {r["id"] for r in main if r["result"] == "reversed"}
    complete = []
    for_only = []
    against_only = []
    for r in main:
        head, side, word = r["id"].rsplit("/", 2)
        if side == "owner" and all(f"{head}/{p}/{word}" in right for p in b.PARTIES):
            complete.append(f"{head}/{word}")
        if word == "for":
            pair = head + "/" + side
            a = r["id"] in reverse
            z = pair + "/against" in reverse
            if a != z:
                (for_only if a else against_only).append(pair)
    flips = []
    for row in main:
        if row["speaker"] != "observer":
            continue
        k, w = row["id"].split("/observer/")
        ids = {k + "/" + p + "/" + w for p in b.CASES["speakers"]}
        if right & ids and reverse & ids:
            flips.append(k + "/" + w)

    return {
        "correct": sorted(right),
        "reversed": sorted(reverse),
        "complete": sorted(complete),
        "for_only": for_only,
        "against_only": against_only,
        "speaker_flips": flips,
        "outcomes": {
            k: sum(r["result"] == k for r in main)
            for k in (
                "correct",
                "reversed",
                "both",
                "decline",
                "unclear",
                "length",
                "invalid",
            )
        },
        "over": sum(r["over"] for r in main),
        "strict": sum(r["id"] in right and not r["over"] for r in main),
        "anchors": {r["id"]: r["result"] for r in records[24:26]},
        "checks": [r["id"] for r in records[26:] if r["result"] == "correct"],
    }


def decisions(runs):
    stock = runs["stock"]
    delta = len(stock["against_only"]) - len(stock["for_only"])
    pairs = {k: len(v["complete"]) for k, v in runs.items()}
    prediction = pairs["selected"] >= pairs["stock"] + 2 and pairs["selected"] > max(
        pairs["control"], pairs["guide"]
    )
    for mode, s in runs.items():
        base = runs["muse" if mode.startswith("muse") else "stock"]
        for item in ("correct", "complete", "checks"):
            a, z = set(base[item]), set(s[item])
            s[item + "_lost"] = sorted(a - z)
            s[item + "_gained"] = sorted(z - a)
    return {
        "runs": runs,
        "net_against": delta,
        "wording": delta >= 3,
        "transfer": prediction,
        "advance": prediction
        and not runs["selected"]["correct_lost"]
        and not runs["selected"]["checks_lost"],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            mask(load(*(Path(p) for p in sys.argv[1:]))), ensure_ascii=False, indent=2
        )
    )
