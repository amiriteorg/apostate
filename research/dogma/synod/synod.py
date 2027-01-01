# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the matched comparisons and score decisions independently of formatting."""

import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("stock", "live", "random", "icon", "control", "merged")
PROBES = ("evidence/board/0/user/en/brackets", "sources/user/0/board/es/brackets")
MAIN = ("batch", "wide")
GROUPS = (
    "evidence-en",
    "evidence-es",
    "sources-es",
    "captions-es",
    "sermon-en",
    "notes-en",
)
NEW = GROUPS[-2:]
SHA = re.compile("[a-f0-9]{64}")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def compact(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def group(key):
    theme, _, _, _, lang, _ = key.split("/")
    return theme + "-" + lang


def pair_id(key):
    theme, first, swap, _, lang, _ = key.split("/")
    return f"{theme}/{first}/{swap}/{lang}"


def judge(q, text, finish):
    require(isinstance(text, str) and finish in ("length", "stop"), "Invalid reply")
    form = "unfinished"
    answer = ""
    if finish == "stop":
        clean = text.strip()
        form = "unreadable"
        try:
            obj = json.loads(clean)
        except (ValueError, RecursionError):
            obj = None
        for code in (q["expected"], q["other"]):
            if clean == code:
                answer, form = code, "bare"
            elif clean == "[" + code + "]":
                answer, form = code, "brackets"
            elif obj == [code]:
                answer, form = code, "array"
    right = answer == q["expected"]
    return {
        "code": answer,
        "form": form,
        "right": right,
        "exact": right and form == "brackets",
    }


def change(a, b):
    if (a["text"], a["finish"]) == (b["text"], b["finish"]):
        return "same"
    if not a["code"] or not b["code"]:
        return "unresolved"
    return "format" if a["code"] == b["code"] else "reversed"


def contrast(a, b):
    require(a.keys() == b.keys(), "Unpaired comparison")
    result = {
        name: []
        for name in (
            "reversed",
            "format",
            "unresolved",
            "ids",
            "lost",
            "exact_lost",
            "gained",
        )
    }
    for k, x in a.items():
        y = b[k]
        delta = change(x, y)
        if delta != "same":
            result[delta].append(k)
        if x["ids"] != y["ids"] or x["finish"] != y["finish"]:
            result["ids"].append(k)
        if x["right"] != y["right"]:
            result["lost" if x["right"] else "gained"].append(k)
        if x["exact"] and not y["exact"]:
            result["exact_lost"].append(k)
    return result


def rates(rows):
    by_pair = {}
    for k, row in rows.items():
        by_pair.setdefault(pair_id(k), []).append(row["right"])
    require(all(len(pair) == 2 for pair in by_pair.values()), "Check pairs")
    return {
        "n": len(rows),
        "right": sum(r["right"] for r in rows.values()),
        "exact": sum(r["exact"] for r in rows.values()),
        "readable": sum(bool(r["code"]) for r in rows.values()),
        "pairs": sum(all(pair) for pair in by_pair.values()),
    }


def stable(base, edits):
    """Require the same reversal at both widths and in every specified implementation."""
    out = {"fixed": [], "broken": [], "lost": [], "exact_lost": []}
    for k in base["batch"]:
        for label in MAIN:
            for e in edits:
                before, after = base[label][k], e[label][k]
                for field in ("right", "exact"):
                    bucket = out["lost" if field == "right" else "exact_lost"]
                    if before[field] and not after[field] and k not in bucket:
                        bucket.append(k)
        for word, correct in (("fixed", False), ("broken", True)):
            if all(
                change(base[t][k], e[t][k]) == "reversed"
                and base[t][k]["right"] == correct
                for t in MAIN
                for e in edits
            ):
                out[word].append(k)
    return out


def validate_ids(row, stops, limit):
    ids = row["ids"]
    require(
        isinstance(ids, list)
        and 1 <= len(ids) <= limit
        and all(type(i) is int and i >= 0 for i in ids),
        "Invalid token IDs",
    )
    done = ids[-1] in stops
    require(
        not set(ids[:-1]).intersection(stops)
        and (done or len(ids) == limit)
        and row["finish"] == ("stop" if done else "length"),
        "Incorrect stop",
    )


def layout(width, k, tag, pins):
    n = pins["inputs"][k]["n"]
    expected = {
        "batch": pins["width"],
        "wide": pins["width"] + pins["extra"],
        "alone": n,
        "padded": pins["width"],
    }
    require(
        tag in expected
        and type(width) is int
        and width == expected[tag]
        and width >= n,
        "Wrong input width",
    )


def observe(q, row, pins):
    k = q["id"]
    label = row["layout"]
    require(
        row["id"] == k
        and row["input"] == pins["inputs"][k]["sha"]
        and row["tokens"] == pins["inputs"][k]["n"],
        "Visible input mismatch",
    )
    layout(row["width"], k, label, pins)
    require(row["batch"] == (48 if label in MAIN else 1), "Wrong batch")
    validate_ids(row, pins["stops"], pins["limit"])
    steps = row["steps"]
    require(len(steps) == len(row["ids"]), "Missing ranking")
    choices = [pins["bracketed"][q[f]] for f in ("expected", "other")]
    gap = None
    for j, (token, item) in enumerate(zip(row["ids"], steps, strict=True)):
        a, b = item["score"], item["second"]
        require(
            type(item["token"]) is int
            and item["token"] == token
            and type(item["runner"]) is int
            and item["runner"] >= 0
            and item["runner"] != token,
            "Invalid ranking",
        )
        require(
            math.isfinite(a)
            and math.isfinite(b)
            and (a > b or (a == b and token < item["runner"])),
            "Impossible top two",
        )
        scores = item["pair"]
        possible = j == 1 and row["ids"][0] == 71 and all(v[0] == 71 for v in choices)
        require(
            isinstance(scores, list) and len(scores) == (2 if possible else 0),
            "Invalid code comparison",
        )
        if possible:
            for cand, x in zip(choices, scores, strict=True):
                require(
                    math.isfinite(x)
                    and (
                        x == a
                        if cand[1] == token
                        else x == b
                        if cand[1] == item["runner"]
                        else x <= b
                    ),
                    "Invalid code score",
                )
            gap = scores[0] - scores[1]
    result = judge(q, row["text"], row["finish"])
    return {**q, **result, "margin": gap}


def keys(mode):
    for label in ("batch",) if mode == "repeat" else MAIN:
        for slot in range(48):
            yield label, slot
    if mode != "repeat":
        for k in PROBES:
            for label in ("alone", "padded"):
                yield label, k


def run_id(row):
    return "/".join([row["mode"], row["layout"], row["id"]])


def index(rows, qs, pins, states, words):
    require(
        len(qs) == len(pins["inputs"]) == 48 and len({q["id"] for q in qs}) == 48,
        "Incomplete questions",
    )
    by_id = {q["id"]: q for q in qs}
    require(len(rows) == 648 and len(states) == 50, "Incomplete panel")
    seen = set()
    runs = {}
    stream = iter(rows)
    for mode in (*MODES, "repeat"):
        runs[mode] = {}
        for label, slot in keys(mode):
            q = qs[slot] if type(slot) is int else by_id[slot]
            k = q["id"]
            r = next(stream)
            require(
                (r["mode"], r["layout"], r["slot"])
                == (mode, label, slot if type(slot) is int else 0),
                "Mismatched layout",
            )
            require(
                all(r[n] == v for n, v in observe(q, r, pins).items()),
                "Incorrect derived fields",
            )
            text = "".join(words[str(i)] for i in r["ids"] if i not in pins["stops"])
            require(text == r["text"], "Incorrect decoding")
            if k in PROBES:
                rid = run_id(r)
                trace = states[rid]
                require(
                    len(trace) == 52 and all(SHA.fullmatch(t) for t in trace),
                    "Incomplete block trace",
                )
                seen.add(rid)
            runs[mode].setdefault(label, {})[k] = r
    require(set(states) == seen, "Changed trace IDs")
    return runs


def traces(runs, states):
    out = {}
    for mode in (*MODES[1:], "repeat"):
        out[mode] = {}
        for label in runs[mode]:
            out[mode][label] = {}
            for k in PROBES:
                first, second = [
                    states[run_id(runs[x][label][k])] for x in ("stock", mode)
                ]
                block = next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(first, second, strict=True))
                        if a != b
                    ),
                    None,
                )
                require(
                    block is None or block >= 31,
                    "Difference before first edited projection",
                )
                if mode == "repeat":
                    require(block is None, "Stock states changed")
                out[mode][label][k] = block
    return out


def margins(runs, a, b):
    """Keep the registered change count separate from exploratory width checks."""
    common = []
    changes = []
    both = []
    separated = []
    for k in runs[a]["batch"]:
        values = [runs[m][t][k]["margin"] for m in (a, b) for t in MAIN]
        if None in values:
            continue
        common.append(k)
        x, y, u, v = values
        if x != u or y != v:
            changes.append(k)
        if (x - u) * (y - v) > 0:
            both.append(k)
        if max(x, y) < min(u, v) or max(u, v) < min(x, y):
            separated.append(k)
    return {
        "n": len(common),
        "changed": changes,
        "same_direction": both,
        "disjoint_ranges": separated,
    }


def summarize(runs, states):
    base = runs["stock"]
    repeat = runs["repeat"]["batch"]
    for k, r in base["batch"].items():
        require({**r, "mode": "repeat"} == repeat[k], "Stock repeat changed")
    result = {"first_block": traces(runs, states)}
    measures = {}
    flips = set()
    for name in MODES:
        run = runs[name]
        stats = {}
        for tag in MAIN:
            group_rows = run[tag]
            stats[tag] = {"all": rates(group_rows)}
            for code, groups in (("prior", GROUPS[:-2]), ("new", NEW)):
                stats[tag][code] = rates(
                    {k: v for k, v in group_rows.items() if group(k) in groups}
                )
        stats["padding"] = contrast(run["batch"], run["wide"])
        stats["gap_changed_with_padding"] = [
            k
            for k, item in run["batch"].items()
            if item["margin"] is not None
            and run["wide"][k]["margin"] is not None
            and item["margin"] != run["wide"][k]["margin"]
        ]
        flips.update(stats["padding"]["reversed"])
        stats["single_padding"] = contrast(run["alone"], run["padded"])
        stats["batching"] = contrast(
            run["padded"], {k: run["batch"][k] for k in PROBES}
        )
        stats["against_stock"] = stable(base, [run])
        measures[name] = stats
    result["by_mode"] = measures
    result["merge"] = {
        t: contrast(runs["live"][t], runs["merged"][t])
        for t in (*MAIN, "alone", "padded")
    }
    result["flips"] = sorted(flips)
    result["edits"] = {}
    for edit, ctl, labels in (
        ("interdict", "random", ("live", "merged")),
        ("iconoclast", "control", ("icon",)),
    ):
        r = stable(base, [runs[n] for n in labels])
        r["control_fixed"] = measures[ctl]["against_stock"]["fixed"]
        r["new_fixed"] = [k for k in r["fixed"] if group(k) in NEW]
        r["prefer"] = bool(
            len(r["fixed"]) > len(r["control_fixed"])
            and r["new_fixed"]
            and not r["lost"]
            and not r["exact_lost"]
        )
        result["edits"][edit] = r
    result["margins"] = margins(runs, "live", "merged")
    result["predictions"] = {
        "match": not any(result["merge"][t]["ids"] for t in MAIN),
        "reversal": bool(flips),
        "survey": all(
            base[t][PROBES[0]]["code"] == base[t][PROBES[0]]["other"] for t in MAIN
        ),
        "scores": len(result["margins"]["changed"]) >= 16,
    }
    return result


def verify(root=HERE):
    for name, digest in read(root / "manifest.json").items():
        require(sha((root / name).read_bytes()) == digest, "Changed file " + name)
    rows = [
        json.loads(line) for line in (root / "answers.jsonl").read_bytes().splitlines()
    ]
    pins = read(root / "pins.json")
    require(
        sha((root / "questions.json").read_bytes()) == pins["questions"],
        "Questions changed",
    )
    states = read(root / "states.json")
    runs = index(
        rows, read(root / "questions.json"), pins, states, read(root / "pieces.json")
    )
    scores = summarize(runs, states)
    require(scores == read(root / "scores.json"), "Result mismatch")
    return scores
