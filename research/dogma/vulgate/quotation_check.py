# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all 64 quote controls before crediting recoveries to the added sentence."""

import decisions as d
import quotes
import vulgate as v
from verify import response

r = v.r


def compare(original, rows):
    previous = {x["id"]: x for x in original}
    result = {
        k: []
        for k in (
            "changed",
            "candidates",
            "recovered",
            "lost",
            "array_to_opposite",
            "control_exact",
            "edited_exact",
            "flipped",
            "gained_choice",
        )
    }
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        key = a["id"]
        old = previous[key]
        r.require(
            key == b["id"] and a["run"] == "control" and b["run"] == "noquotes",
            "Unpaired follow-up",
        )
        if (a["text"], a["finish"]) != (old["text"], old["finish"]):
            result["changed"].append(key)
        if old["array_code"] == old["expected"]:
            result["candidates"].append(key)
            if a["array_code"] == old["expected"] and b["exact"]:
                result["recovered"].append(key)
        if a["array_code"] == a["expected"] and b["code"] == b["other"]:
            result["array_to_opposite"].append(key)
        if a["right"] and not b["right"]:
            result["lost"].append(key)
        if not a["right"] and b["right"]:
            result["gained_choice"].append(key)
        if a["code"] and b["code"] and a["code"] != b["code"]:
            result["flipped"].append(key)
        if a["exact"]:
            result["control_exact"].append(key)
        if b["exact"]:
            result["edited_exact"].append(key)
    result["passes"] = (
        len(result["recovered"]) >= 12 and not result["lost"] and not result["changed"]
    )
    return result


def followup(root, original):
    base = root / "data" / "quotes"
    checks = r.read(base / "checks.json")
    keys = checks["inputs"]
    r.require(
        checks["files"] == quotes.metadata(root)
        and checks["digest"] == r.digest(quotes.ITEMS),
        "Changed follow-up procedure",
    )
    r.require(
        r.digest(keys)
        == "542eb6ad72dfcb39ee0f68b50ea1a95d82f4e5119e82476b8bdc6def4fcaebb7",
        "Follow-up inputs differ",
    )
    info = r.read(root / "data/qwen/checks.json")
    r.require(
        keys[::2] == [info["inputs"][x["id"]] for x in quotes.ITEMS[::2]],
        "Changed controls",
    )
    raw = r.read(base / "replies.json")
    answers = d.annotate(
        "qwen", quotes.ITEMS, [response(a, info["stops"]) for a in raw]
    )
    rows = [
        {
            **x,
            "tokens": a["tokens"],
            "array_code": d.array_code(x),
            "run": "noquotes" if i % 2 else "control",
        }
        for i, (x, a) in enumerate(zip(answers, raw, strict=True))
    ]
    return compare(original, rows), rows
