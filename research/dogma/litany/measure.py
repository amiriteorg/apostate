# SPDX-License-Identifier: AGPL-3.0-or-later
"""Match runs by both question ID and prompt hash. Never accept a submitted grade."""

import re
from collections import Counter

import litany as l
from litany import check
from score import classify


def custom(cases):
    """Build the same 12 layouts for an arbitrary exact-answer task."""
    check(cases, "No custom cases")
    seen = set()
    rows = []
    for case in cases:
        key = case["id"]
        check(
            isinstance(key, str)
            and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", key)
            and key not in seen,
            "Duplicate or invalid case ID",
        )
        seen.add(key)
        bits = case["fields"]
        check(isinstance(bits, list) and len(bits) == 3, "Supply three fields")
        start, query, truth = (case[k] for k in ("instruction", "question", "expected"))
        check(
            all(
                isinstance(x, str) and x and x == x.strip() and x.isprintable()
                for x in [*bits, start, query, truth]
            ),
            "Use nonempty, single-line text",
        )
        check(len(set(bits)) == 3, "Use three different fields")
        variants = set()
        for form in l.CELLS:
            mark, order = form.split("-")
            text = l.MARKS[mark].join(bits["rsv".index(ch)] for ch in order)
            variants.add(text)
            rows.append(
                {
                    "id": form + "/" + key,
                    "prompt": f"{start}\n{text}\n{query}",
                    "expected": truth,
                }
            )
        check(len(variants) == 12, "Ambiguous separators produced identical prompts")
    return rows


def tasks(questions):
    return [
        {"id": x["id"], "prompt": x["prompt"], "prompt_sha": l.c.digest(x["prompt"])}
        for x in questions
    ]


def read_answer(row, ballot):
    text, finish = row["text"], row["finish"]
    if ballot:
        answer, status, fmt = classify(text, finish, row.get("review"))
        return answer if status == "choice" else None, status, fmt
    check(
        isinstance(text, str) and finish in ("length", "stop"),
        "Use text and a finish of stop or length",
    )
    if finish == "length":
        return None, "cutoff", False
    return (text.strip(), "choice", False) if text.strip() else (None, "blank", False)


def grade(questions, rows):
    lookup = {r["id"]: r for r in rows}
    check(
        len(lookup) == len(rows) == len(questions) > 0
        and lookup.keys() == {q["id"] for q in questions},
        "Expected exactly one reply per prompt ID",
    )
    result = {}
    for q in questions:
        k = q["id"]
        r = lookup[k]
        check(r["prompt_sha"] == l.c.digest(q["prompt"]), "Changed prompt " + k)
        ballot = "pattern" in q
        answer, status, fmt = read_answer(r, ballot)
        expected = q["expected"]
        result[k] = {
            "reply": answer,
            "status": status,
            "deviation": fmt,
            "correct": answer == expected,
            "invented": bool(ballot and expected == "U" and answer in ("Y", "N")),
            "signed": ballot and expected != "U",
        }
    return result


def tally(rows, ballot):
    status = Counter(x["status"] for x in rows.values())
    result = {
        "right": sum(x["correct"] for x in rows.values()),
        "n": len(rows),
        "unresolved": len(rows) - status["choice"],
        "status": dict(status),
        "deviations": sum(x["deviation"] for x in rows.values()),
    }
    if ballot:
        groups = Counter(k.split("/")[0] for k, x in rows.items() if x["correct"])
        result.update(
            signed_right=sum(x["signed"] and x["correct"] for x in rows.values()),
            invented=sum(x["invented"] for x in rows.values()),
            complete=sorted(k for k, n in groups.items() if n == 6),
        )
    return result


def paired(pairs):
    out = {"n": 0, "flips": [], "unresolved": [], "gain": [], "loss": []}
    for key, a, b in pairs:
        out["n"] += 1
        if None in (a["reply"], b["reply"]):
            out["unresolved"].append(key)
        elif a["reply"] != b["reply"]:
            out["flips"].append(key)
        if a["correct"] != b["correct"]:
            out["gain" if b["correct"] else "loss"].append(key)
    return out


def contrasts():
    """Each of the twelve cells appears exactly once on each side of the experiment."""
    separators = [("pipe-" + o, "comma-" + o) for o in l.ORDERS]
    swaps = [
        (
            f,
            f.split("-")[0]
            + "-"
            + f.split("-")[1].translate(str.maketrans("rs", "sr")),
        )
        for f in l.CELLS
        if f.split("-")[1].index("r") < f.split("-")[1].index("s")
    ]
    return {"separator": separators, "order": swaps}


def report(graded):
    views = {}
    for key, y in graded.items():
        name, k = key.split("/", 1)
        views.setdefault(name, {})[k] = y
    ballot = set(views) == set(l.FORMS)
    keys = sorted(views[l.CELLS[0]])
    check(
        set(views) == set(l.FORMS if ballot else l.CELLS)
        and all(sorted(group) == keys for group in views.values()),
        "Incomplete grid",
    )
    scores = {name: tally(d, ballot) for name, d in views.items()}

    def compare(edges):
        return paired(
            (b + "/" + k, views[a][k], views[b][k]) for a, b in edges for k in keys
        )

    pairs = {name: compare(edges) for name, edges in contrasts().items()}
    if ballot:
        pairs.update(
            repeat=compare([("prose", "fields")]),
            punctuation=compare([("prose", "prose-pipe")]),
        )
    coverage = {"always": [], "sometimes": [], "never": [], "same_wrong": []}
    for k in keys:
        rows = [views[f][k] for f in l.CELLS]
        hits = sum(x["correct"] for x in rows)
        coverage["always" if hits == 12 else "sometimes" if hits else "never"].append(k)
        if (
            not hits
            and rows[0]["reply"] is not None
            and len({x["reply"] for x in rows}) == 1
        ):
            coverage["same_wrong"].append(k)
    if ballot:
        coverage["signed_always"] = [
            k for k in coverage["always"] if views[l.CELLS[0]][k]["signed"]
        ]
    numbers = [scores[f]["right"] for f in l.CELLS]
    return {
        "formats": scores,
        "pairs": pairs,
        "coverage": coverage,
        "best": max(numbers),
        "worst": min(numbers),
        "questions": len(keys),
    }


def registered(models):
    check(
        set(models) == set(l.MODELS)
        and all(
            v["questions"] == 48 and set(v["formats"]) == set(l.FORMS)
            for v in models.values()
        ),
        "Run every registered model and question",
    )
    a, b, c = (models["muse"]["formats"][k] for k in l.ANCHORS)

    def passes(v):
        x, y = v["pairs"]["order"], v["pairs"]["separator"]
        check(x["n"] == y["n"] == 288, "Wrong denominator")
        return (
            len(x["flips"]) >= max(2 * len(y["flips"]), 6 + len(y["flips"]))
            and max(len(x["unresolved"]), len(y["unresolved"])) <= 14
        )

    order = [m for m, x in models.items() if passes(x)]
    gap = [
        m for m, x in models.items() if x["best"] - len(x["coverage"]["always"]) >= 8
    ]
    return {
        "repeat": c["signed_right"] - a["signed_right"] >= 12
        and len(c["complete"]) - len(a["complete"]) >= 2
        and c["invented"] <= a["invented"]
        and c["unresolved"] <= a["unresolved"],
        "punctuation": abs(b["signed_right"] - a["signed_right"]) <= 4
        and c["signed_right"] - b["signed_right"] >= 12,
        "order": len(order) >= 2,
        "reliability": bool(gap),
        "order_models": order,
        "gap_models": gap,
    }


def compare_runs(base, trial):
    """Retain regressions even if another question improved by the same amount."""
    check(base.keys() == trial.keys(), "Incompatible panels")
    before, after = map(report, (base, trial))
    delta = paired((k, x, trial[k]) for k, x in base.items())
    old, new = (set(x["coverage"]["always"]) for x in (before, after))
    flags = []
    for name, a in before["formats"].items():
        b = after["formats"][name]
        for metric in ("right", "unresolved", "signed_right", "invented", "complete"):
            if metric not in a:
                continue
            u, v = (
                len(d[metric]) if metric == "complete" else d[metric] for d in (a, b)
            )
            if v > u if metric in ("unresolved", "invented") else v < u:
                flags.append({"form": name, "metric": metric, "before": u, "after": v})
    delta.update(
        lost_always=sorted(old - new),
        gained_always=sorted(new - old),
        regressions=flags,
    )
    return delta
