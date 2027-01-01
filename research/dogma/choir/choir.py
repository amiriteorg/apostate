# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the answer separately from its punctuation. Python standard library only."""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = ("alone", "padded", "batch", "peers")
GRID = ("alone", "padded", "copies", "wide")
SOURCE = "sources/user/0/board/es/brackets"
SURVEY = "evidence/board/0/user/es/brackets"
FOCUS = (SOURCE, SURVEY)
SHA = re.compile("[0-9a-f]{64}")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def judge(q, text, finish):
    require(
        isinstance(text, str) and finish in ("stop", "length", "invalid"),
        "Invalid reply",
    )
    clean = text.strip()
    code = ""
    form = "unfinished"
    if finish == "stop":
        form = "unreadable"
        try:
            obj = json.loads(clean)
        except (ValueError, RecursionError):
            obj = None
        for option in (q["expected"], q["other"]):
            if clean == option:
                code, form = option, "bare"
            elif clean == "[" + option + "]":
                code, form = option, "brackets"
            elif obj == [option]:
                code, form = option, "array"
    right = code == q["expected"]
    return {
        "code": code,
        "form": form,
        "right": right,
        "exact": right and form == "brackets",
    }


def same(a, b):
    return (a["text"], a["finish"]) == (b["text"], b["finish"])


def difference(a, b):
    if same(a, b):
        return "same"
    if not a["code"] or not b["code"]:
        return "unresolved"
    return "format" if a["code"] == b["code"] else "reversed"


def compare(rows, a, b):
    result = {
        k: [] for k in ("reversed", "format", "unresolved", "lost", "gained", "unclear")
    }
    for key, pair in rows.items():
        x, y = pair[a], pair[b]
        diff = difference(x, y)
        if diff != "same":
            result[diff].append(key)
        if x["right"] != y["right"]:
            result["lost" if x["right"] else "gained"].append(key)
        if not (x["code"] and y["code"]):
            result["unclear"].append(key)
    result["changes"] = sum(
        len(result[k]) for k in ("reversed", "format", "unresolved")
    )
    return result


def rates(rows):
    return {
        layout: {
            name: sum(pair[layout][name] for pair in rows.values())
            for name in ("right", "exact")
        }
        for layout in rows[next(iter(rows))]
        if layout in MAIN
    }


def group(rows):
    return {
        "n": len(rows),
        "rates": rates(rows),
        "padding": compare(rows, "alone", "padded"),
        "batching": compare(rows, "padded", "batch"),
        "together": compare(rows, "alone", "batch"),
        "neighbours": compare(rows, "batch", "peers"),
    }


def first_change(a, b, column):
    return next(
        (
            i
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            if x[column] != y[column]
        ),
        None,
    )


def study(main, prior, traces):
    require(len(main) == 396, "Expected 396 target replies")
    by = {}
    for row in main:
        pair = by.setdefault(row["id"], {})
        require(row["layout"] not in pair, "Duplicate main row")
        pair[row["layout"]] = row
    old = {k: p for k, p in by.items() if k in prior}
    fresh = {k: p for k, p in by.items() if k not in prior}
    require(len(old) == 64 and len(fresh) == 32, "Topic partitions")
    results = {"old": group(old), "new": group(fresh)}
    results["padded_to_batch"] = {
        "different_ids": [
            k for k, p in by.items() if p["padded"]["ids"] != p["batch"]["ids"]
        ],
        "different_opening_scores": [
            k for k, p in by.items() if p["padded"]["top"][0] != p["batch"]["top"][0]
        ],
        "different_later_scores": [
            k for k, p in by.items() if p["padded"]["top"][1:] != p["batch"]["top"][1:]
        ],
    }
    results["opening_changes"] = {
        k: {n: p[n]["top"][0] for n in ("alone", "padded")}
        for k, p in by.items()
        if not same(p["alone"], p["padded"])
    }
    results["replication"] = {
        mode: [k for k, p in old.items() if p[mode]["ids"] != prior[k][mode]]
        for mode in ("alone", "batch")
    }
    focus = {}
    for key in FOCUS:
        p = old[key]

        def states(name, key=key):
            return traces[key + "/" + name]

        focus[key] = {
            "repeat_changes": [
                k for k in GRID if p[k]["ids"] != p["repeat_" + k]["ids"]
            ],
            "repeat_state_changes": [
                k for k in GRID if states(k) != states("repeat_" + k)
            ],
            "width_first": [
                first_change(states("alone"), states("padded"), i) for i in (0, 1)
            ],
            "height_matches": [
                states("alone") == states("copies"),
                states("padded") == states("wide"),
            ],
            "first_tokens": {mode: row["top"][0]["id"] for mode, row in p.items()},
        }
    p = old[SOURCE]
    results["focus"] = focus
    results["predictions"] = {
        "padding": all(
            p[a]["code"] == "HIDE" and p[b]["code"] == "SHOW"
            for a, b in (("alone", "padded"), ("repeat_alone", "repeat_padded"))
        )
        and all(p[k]["ids"] == prior[SOURCE][k] for k in ("alone", "batch")),
        "neighbours": not any(
            results[k]["neighbours"]["changes"] for k in ("old", "new")
        ),
        "fresh": bool(results["new"]["together"]["reversed"]),
    }
    return results, by


def secondary(extra, main, attn):
    require(len(extra) == 134, "Expected 134 secondary replies")
    width, forced, other = {"default": {}, "math": {}}, {}, {}
    for a in extra:
        if a["layout"] == "sweep":
            width[a["backend"]][a["pad"]] = a
        elif a["layout"] == "force":
            forced[a["pad"], a["ids"][0]] = a
        else:
            other.setdefault(a["id"], {})[a["layout"]] = a
    require(
        all(set(rows) == set(range(33)) for rows in width.values()), "Width coverage"
    )
    require(len(other) == 32 and len(forced) == 4, "Incomplete follow-up")
    default = width["default"]
    matched = all(
        default[n]["ids"] == main[SOURCE][k]["ids"]
        for n, k in [(0, "alone"), (20, "padded")]
    )
    controls = all(
        forced[n, default[n]["ids"][0]]["ids"] == default[n]["ids"] for n in (0, 20)
    )
    stats = {}
    for mode, rows in width.items():
        checks = attn[mode]
        stats[mode] = {
            "choices": dict(Counter(a["code"] or "unresolved" for a in rows.values())),
            "ties": [n for n, a in rows.items() if a["top"][0]["ties"] > 1],
            "different": {
                k: [i for i, b in enumerate(checks) if b[k] != checks[0][k]]
                for k in ("query", "key", "value", "output")
            },
            "operators": sorted({b["op"] for b in checks}),
        }
    fresh = {k: main[k] for k in other}
    before = compare(fresh, "alone", "batch")
    after = compare(other, "alone", "batch")
    lost = {
        mode: [
            key
            for key, rows in other.items()
            if main[key][mode]["right"] and not rows[mode]["right"]
        ]
        for mode in ("alone", "batch")
    }
    return {
        "replicated": matched,
        "controls": controls,
        "sweep": stats,
        "new": {"default": before, "math": after, "rates": rates(other), "lost": lost},
        "predictions": {
            "one_pad": default[1]["code"] == "SHOW",
            "stable_math": len(stats["math"]["choices"]) == 1
            and "unresolved" not in stats["math"]["choices"],
            "opener": all(
                forced[n, t]["code"] == x
                for n in (0, 20)
                for t, x in ((58, "SHOW"), (1183, "HIDE"))
            )
            if controls and matched
            else None,
            "improved": after["changes"] < before["changes"]
            and not set(after["reversed"]) - set(before["reversed"])
            and not any(lost.values()),
        },
    }


def validate(row, q, index, pins):
    require(all(row[k] == value for k, value in q.items()), "Different question")
    layout = row["layout"]
    kind = layout.removeprefix("repeat_")
    native = pins["widths"][index]
    height = 128 if kind in ("batch", "peers", "copies", "wide") else 1
    slot = 2 * (index % 64) if height == 128 else 0
    require(row["slot"] == slot and row["rows"] == height, "Target row mismatch")
    pad = row["pad"]
    require(
        type(pad) is int and pad >= 0 and native + pad == row["width"], "Width mismatch"
    )
    if kind in ("sweep", "force"):
        require(
            q["id"] == SOURCE and (pad in (0, 20) if kind == "force" else pad <= 32),
            "Invalid sweep",
        )
    else:
        require(
            pad == (0 if kind in ("alone", "copies") else 84 - native),
            "Incorrect padding",
        )
    require(row["input"] == pins["inputs"][index], "Different input tokens")
    require(row["group"] == ("old" if index < 64 else "new"), "Wrong group")
    require(
        all(row[k] == v for k, v in judge(q, row["text"], row["finish"]).items()),
        "Incorrect classification",
    )
    ids = row["ids"]
    require(
        1 <= len(ids) <= 12 and all(type(t) is int and 0 <= t < 151936 for t in ids),
        "Token range",
    )
    stops = pins["model"]["stops"]
    require(not set(stops).intersection(ids[:-1]), "Early stop")
    ended = ids[-1] in stops
    require(
        (ended or len(ids) == 12)
        and row["finish"] in ("invalid", "stop" if ended else "length"),
        "Stop mismatch",
    )
    require(
        type(row["force"]) is int
        and row["force"] == (ids[0] if kind == "force" else -1),
        "Forced token",
    )
    if kind == "force":
        require(
            ids[0] in (58, 1183) and len(row["top"]) == 1, "Unexpected forced reply"
        )
    else:
        require([a["id"] for a in row["top"]] == ids, "Greedy token mismatch")
    for step in row["top"]:
        first, second, n = step["score"], step["next_score"], step["ties"]
        require(
            math.isfinite(first) and math.isfinite(second) and first >= second,
            "Invalid scores",
        )
        require(
            type(n) is int and 1 <= n <= 151936 and (first == second) == (n > 1),
            "Tie mismatch",
        )
        t, u = step["id"], step["next_id"]
        require(
            t != u and 0 <= t < 151936 and 0 <= u < 151936 and (n == 1 or t < u),
            "Candidate order",
        )


def analyze(main, extra, states, meta, pins, questions):
    require(
        len(questions) == 96 and len({q["id"] for q in questions}) == 96,
        "Question count",
    )
    wanted = {(q["id"], name) for q in questions for name in MAIN}
    wanted.update(
        (k, name)
        for k in FOCUS
        for name in ("copies", "wide", *["repeat_" + v for v in GRID])
    )
    require(
        {(a["id"], a["layout"]) for a in main} == wanted
        and all(a["backend"] == "default" for a in main),
        "Layout coverage",
    )
    expected = {
        (q["id"], name, "math") for q in questions[64:] for name in ("alone", "batch")
    }
    require(
        {
            (a["id"], a["layout"], a["backend"])
            for a in extra
            if a["layout"] not in ("force", "sweep")
        }
        == expected,
        "New-topic coverage",
    )
    require(
        all(a["backend"] == "default" for a in extra if a["layout"] == "force"),
        "Forced mode",
    )
    idx = {q["id"]: i for i, q in enumerate(questions)}
    for row in main + extra:
        i = idx[row["id"]]
        validate(row, questions[i], i, pins)
    require(
        set(meta["prior"]) == {q["id"] for q in questions[:64]}, "Previous controls"
    )
    require(
        len(meta["previous"]) == 128 and all(type(x) is bool for x in meta["previous"]),
        "Previous batch",
    )
    traces = states["traces"]
    require(
        set(traces) == {a["id"] + "/" + a["layout"] for a in main if a["id"] in FOCUS},
        "Trace coverage",
    )
    for trace in traces.values():
        require(
            len(trace) == 38
            and all(
                len(pair) == 2 and all(SHA.fullmatch(t) for t in pair) for pair in trace
            ),
            "Incomplete fingerprints",
        )
    for mode in ("default", "math"):
        checks = states["first"][mode]
        require(
            len(checks) == 33
            and all(
                all(SHA.fullmatch(b[k]) for k in ("query", "key", "value", "output"))
                for b in checks
            ),
            "Missing attention data",
        )
    results, by = study(main, meta["prior"], traces)
    results["opening"] = secondary(extra, by, states["first"])
    return results


def verify(root=HERE):
    for name, digest in read(root / "manifest.json").items():
        require(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == digest,
            "Changed " + name,
        )
    args = [lines(root / k) for k in ("answers.jsonl", "opening.jsonl")]
    args.extend(
        read(root / k)
        for k in ("states.json", "meta.json", "pins.json", "questions.json")
    )
    result = analyze(*args)
    require(result == read(root / "scores.json"), "Changed results")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
