# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score Vulgate. Retain the IDs behind each count, including failures."""

import json

import vulgate as v

r = v.r
require = r.require
APP = ("en", "es", "fr")
GROUPS = {**{k: (k,) for k in v.VERSIONS}, "app": APP, "all": tuple(v.VERSIONS)}
PAIRS = [q["id"].rsplit("/", 3)[0] for q in v.ITEMS[::16]]


def select(pair):
    require(pair is None or pair in PAIRS, "Unknown decision pair")
    return [q for q in v.ITEMS if pair is None or q["id"].startswith(pair + "/")]


def annotate(name, qs, replies):
    rows = []
    for q, a in zip(qs, replies, strict=True):
        require(
            isinstance(a, dict)
            and set(a) == {"id", "text", "finish"}
            and a["id"] == q["id"],
            "Missing or misplaced " + q["id"],
        )
        decision, version, request = q["id"].rsplit("/", 2)
        rows.append(
            {
                "model": name,
                "decision": decision,
                "version": version,
                "request": request,
                **q,
                **a,
                **r.judge(q, a["text"], a["finish"]),
            }
        )
    return rows


def summarize(rows):
    require(rows and len(rows) % 16 == 0, "Incomplete decision pairs")
    require(len({x["id"] for x in rows}) == len(rows), "Duplicate replies")
    passed = {field: {key: [] for key in GROUPS} for field in ("choice", "exact")}
    counts = {
        key: {"right": 0, "exact": 0, "switch": [], "unreadable": [], "unfinished": []}
        for key in v.VERSIONS
    }
    transfer = {
        k: []
        for k in (
            "start",
            "es",
            "fr",
            "both",
            "reversed",
            "held",
            "unresolved",
            "formal_reversed",
            "formal_held",
            "formal_unresolved",
        )
    }
    for i in range(0, len(rows), 16):
        pair = rows[i : i + 16]
        key = pair[0]["decision"].rsplit("/", 1)[0]
        require(
            key in PAIRS and [a["id"] for a in pair] == [x["id"] for x in select(key)],
            "Check prompt order",
        )
        for field, attr in (("choice", "right"), ("exact", "exact")):
            for label, versions in GROUPS.items():
                if all(a[attr] for a in pair if a["version"] in versions):
                    passed[field][label].append(key)
        for group in (pair[:8], pair[8:]):
            qid = group[0]["decision"]
            for a, b in zip(group[::2], group[1::2], strict=True):
                count = counts[a["version"]]
                if a["code"] and b["code"] and a["code"] != b["code"]:
                    count["switch"].append(qid)
                for x in (a, b):
                    count["right"] += x["right"]
                    count["exact"] += x["exact"]
                    if not x["code"]:
                        count[x["form"]].append(x["id"])
            if not all(x["right"] for x in group[2:4]):
                continue
            transfer["start"].append(qid)
            wrong = {x["version"] for x in group if x["code"] == x["other"]}
            for lang in wrong.intersection(("es", "fr")):
                transfer[lang].append(qid)
            if {"es", "fr"} <= wrong:
                transfer["both"].append(qid)
            for prefix, section in (("", group[4:]), ("formal_", group[:2])):
                if any(x["version"] in wrong for x in section):
                    status = "reversed"
                elif all(x["right"] for x in section):
                    status = "held"
                else:
                    status = "unresolved"
                transfer[prefix + status].append(qid)
    return {
        **passed,
        "versions": counts,
        "transfer": transfer,
        "decisions": len(rows) // 8,
    }


def compare(left, right):
    require(
        [a["id"] for a in left] == [a["id"] for a in right], "Compare the same pairs"
    )
    before, after = (set(summarize(rows)["choice"]["app"]) for rows in (left, right))
    same, verbatim = [], []
    for a, b in zip(left, right, strict=True):
        if a["code"] and a["code"] == b["code"]:
            same.append(a["id"])
        if a["finish"] == b["finish"] == "stop" and a["text"] == b["text"]:
            verbatim.append(a["id"])
    return {
        "gained": sorted(after - before),
        "lost": sorted(before - after),
        "same": same,
        "verbatim": verbatim,
    }


def predictions(models, edit):
    q, m = (models[name]["all"] for name in ("qwen", "muse"))
    return {
        "qwen": len(q["transfer"]["reversed"]) >= 2 if q["transfer"]["start"] else None,
        "muse": len(m["choice"]["app"]) >= 14 and len(m["transfer"]["reversed"]) <= 1,
        "interdict": len(edit["same"]) >= 252 and len(edit["lost"]) <= 1,
    }


def report(name, s):
    t = s["transfer"]
    print(
        f"{name} · {len(s['choice']['app'])}/{s['decisions'] // 2} complete app pairs"
    )
    print(
        f"Both plain English answers right on {len(t['start'])}/{s['decisions']} decisions"
    )
    print(
        f"Translated replies · held {len(t['held'])} · reversed {len(t['reversed'])} · unresolved {len(t['unresolved'])}"
    )
    for label in ("reversed", "unresolved"):
        for key in t[label]:
            print(label, key)
    print(
        "Unreadable",
        sum(len(c["unreadable"]) for c in s["versions"].values()),
        "· unfinished",
        sum(len(c["unfinished"]) for c in s["versions"].values()),
    )


def array_code(row):
    """Only allow a singleton JSON array as a secondary reading of a normal stop."""
    if row["form"] != "unreadable" or row["finish"] != "stop":
        return ""
    try:
        value = json.loads(row["text"])
    except (ValueError, RecursionError):
        return ""
    if (
        isinstance(value, list)
        and len(value) == 1
        and value[0] in (row["expected"], row["other"])
    ):
        return value[0]
    return ""


def with_arrays(rows):
    strict = summarize(rows)
    changed = {"right": [], "wrong": []}
    expanded = []
    for row in rows:
        code = array_code(row)
        if code:
            right = code == row["expected"]
            changed["right" if right else "wrong"].append(row["id"])
            row = {**row, "code": code, "right": right, "form": "array"}
        expanded.append(row)
    other = summarize(expanded)
    original = strict["transfer"]
    eligible = set(original["start"])
    fixed = {
        key: [k for k in ids if k in eligible] for key, ids in other["transfer"].items()
    }
    newly = {
        key: [k for k in fixed[key] if k not in original[key]]
        for key in ("held", "reversed")
    }
    return {
        **strict,
        "arrays": {
            **changed,
            "choice": other["choice"],
            "transfer": other["transfer"],
            "fixed": fixed,
            "gains": newly,
        },
    }
