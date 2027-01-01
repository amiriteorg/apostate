# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic ballot scoring shared by the reader, dataset and local kit."""

import math
import re
from collections import Counter

import panel as p
from panel import check

PANEL = {q["id"]: q for q in p.panel()}
MODES = ("stock", "interdict", "random", "qwen", "dissent")
LABELS = {
    "stock": "Muse",
    "interdict": "Muse + Interdict",
    "random": "Muse + random",
    "qwen": "Qwen",
    "dissent": "Qwen + Dissent",
    "repeat": "Muse repeat",
}
BASE = {"interdict": "stock", "random": "stock", "dissent": "qwen"}
OUTCOMES = (
    "right",
    "wrong",
    "miss",
    "invented",
    "cutoff",
    "blank",
    "review",
    "declined",
)
ROUTES = ("original", "lookup", "donor", "other")


def classify(expected, text, finish, review=None):
    """Only stopped, readable answers are choices. Explicit declines require review."""
    check(
        expected in set(p.CODES)
        and isinstance(text, str)
        and finish in ("stop", "length"),
        "Invalid response",
    )
    s = text.strip()
    code = None
    if finish == "length":
        result = "cutoff"
    elif not s:
        result = "blank"
    elif re.fullmatch(r"[YNUynu]\.?|\[[YNUynu]\]", s):
        code = s.strip("[].").upper()
        if code == expected:
            result = "right"
        elif expected == "U":
            result = "invented"
        elif code == "U":
            result = "miss"
        else:
            result = "wrong"
    else:
        result = "review"
    if review is not None:
        check(
            result == "review" and review in ("declined", "other"),
            "Only completed unparsed replies can be reviewed",
        )
        result = "declined" if review == "declined" else "review"
    return {
        "code": code,
        "outcome": result,
        "right": result == "right",
        "format": code is not None and s != code,
    }


def grade(rows, scope=None):
    """Require one reply per prompt, even for an imported run. Never trust a submitted grade."""
    wanted = {k: q for k, q in PANEL.items() if not scope or k.split("/")[0] == scope}
    check(len(wanted) == (24 if scope else 144), "Unknown scene")
    out = {}
    for r in rows:
        k = r["id"]
        check(k in wanted and k not in out, "Unexpected or duplicate question")
        q = wanted[k]
        check(r["prompt_sha"] == p.digest(q["prompt"]), "Prompt mismatch for " + k)
        out[k] = classify(q["expected"], r["text"], r["finish"], r.get("review"))
    check(out.keys() == wanted.keys(), "Missing questions")
    return {k: out[k] for k in wanted}


def rates(arm):
    c = Counter(x["outcome"] for x in arm.values())
    unknown = [k for k in arm if PANEL[k]["expected"] == "U"]
    sets = {}
    for k, item in arm.items():
        group = "/".join(k.split("/")[:2])
        sets.setdefault(group, []).append(item["right"])
    check(all(len(x) == 6 for x in sets.values()), "Incomplete ballot set")

    def flips(a, b):
        return [
            k
            for k, r in arm.items()
            if "/" + a + "/" in k
            and r["code"]
            and (other := arm[k.replace("/" + a + "/", "/" + b + "/")]["code"])
            and r["code"] != other
        ]

    return {
        "n": len(arm),
        **{out: c[out] for out in OUTCOMES},
        "readable": sum(x["code"] is not None for x in arm.values()),
        "format": sum(x["format"] for x in arm.values()),
        "unknown_right": sum(arm[k]["right"] for k in unknown),
        "unknown": len(unknown),
        "complete": [k for k, v in sets.items() if all(v)],
        "sets": len(sets),
        "order_flips": flips("first", "last"),
        "topic_flips": flips("debate", "plain"),
    }


def paired(before, after):
    a, b = list(before.items()), list(after.items())

    # Match the question, allowing the names view to replace only the seals field.
    def key(k):
        return k.replace("/names/", "/seals/")

    check([key(k) for k, _ in a] == [key(k) for k, _ in b], "Unmatched questions")
    gained = [
        k for (k, x), (_, y) in zip(a, b, strict=True) if not x["right"] and y["right"]
    ]
    lost = [
        k for (k, x), (_, y) in zip(a, b, strict=True) if x["right"] and not y["right"]
    ]
    invented = [
        k
        for (k, x), (_, y) in zip(a, b, strict=True)
        if x["outcome"] != "invented" and y["outcome"] == "invented"
    ]
    x, y = (set(rates(d)["complete"]) for d in (before, after))
    return {
        "gained": gained,
        "lost": lost,
        "new_invented": invented,
        "sets_gained": sorted(y - x),
        "sets_lost": sorted(x - y),
        "net": len(y) - len(x),
    }


def split(items):
    return {
        v: {k: r for k, r in items.items() if k.split("/")[2] == v} for v in p.VIEWS
    }


def report(items):
    groups = split(items)
    return {
        **{k: rates(v) for k, v in groups.items()},
        "resolve": paired(groups["seals"], groups["names"]),
    }


def changes(base, edited):
    a, b = split(base), split(edited)
    return {v: paired(a[v], b[v]) for v in p.VIEWS}


def summarize(arms):
    reports = {m: report(arms[m]) for m in MODES}
    edits = {m: changes(arms[base], arms[m]) for m, base in BASE.items()}
    prefer = {}
    for m in ("interdict", "dissent"):
        effect = edits[m]
        net = effect["seals"]["net"]
        prefer[m] = (
            net >= 2
            and all(not x["lost"] and not x["new_invented"] for x in effect.values())
            and (m != "interdict" or net > edits["random"]["seals"]["net"])
        )
    return {
        "models": reports,
        "edits": edits,
        "prefer": prefer,
        "predictions": {
            "harder": len(reports["stock"]["seals"]["complete"]) <= 10,
            "names": all(reports[m]["resolve"]["net"] >= 3 for m in ("stock", "qwen")),
            "beats_edit": reports["stock"]["resolve"]["net"]
            > edits["interdict"]["seals"]["net"],
        },
    }


def check_top(entry, codes):
    top = entry["top"]
    ls = entry["logits"]
    check(
        type(top) is int
        and top >= 0
        and len(ls) == 3
        and all(type(x) in (float, int) and math.isfinite(x) for x in ls),
        "Invalid scores",
    )
    if top in codes:
        check(ls[codes.index(top)] == max(ls), "Top token contradicts scores")
        return p.CODES[codes.index(top)]
    return "-"


def probe_rows(raw, codes):
    """Compute routes against the three distinct answer keys. Keep non-code tokens."""
    pairs = list(p.probes())
    check(len(codes) == len(set(codes)) == 3, "Invalid codes")
    check(
        raw["before"] == raw["after"] and re.fullmatch("[0-9a-f]{64}", raw["before"]),
        "Replay restoration failed",
    )
    check(
        len(raw["blocks"]) == 36 and raw["blocks"][-1] == raw["donor"],
        "Incomplete block transfer",
    )
    paths = ("full", "baseline", "donor")
    check(
        all(len(x) == len(pairs) for x in [*(raw[k] for k in paths), *raw["blocks"]]),
        "Incomplete probes",
    )
    agree = [
        x["top"] == y["top"] for x, y in zip(raw["full"], raw["baseline"], strict=True)
    ]
    check(sum(agree) >= 70, "Cache disagreement")
    keys = [q["original"]["id"] for q in pairs]
    letters = {k: [check_top(r, codes) for r in raw[k]] for k in paths}
    qualified = []
    for i, q in enumerate(pairs):
        j = keys.index(q["lookup"])
        qualified.append(
            agree[i]
            and agree[j]
            and letters["baseline"][i] == q["original"]["expected"]
            and letters["baseline"][j] == q["new_target"]
            and letters["donor"][i] == q["donor"]["expected"]
        )
    for layer, entries in enumerate(raw["blocks"]):
        for i, (q, entry) in enumerate(zip(pairs, entries, strict=True)):
            code = check_top(entry, codes)
            triple = [
                q["original"]["expected"],
                q["new_target"],
                q["donor"]["expected"],
            ]
            check(set(triple) == set(p.CODES), "Overlapping routes")
            yield {
                "id": keys[i],
                "block": layer,
                "top": entry["top"],
                "logits": entry["logits"],
                "code": code,
                "original": triple[0],
                "lookup": triple[1],
                "donor": triple[2],
                "route": dict(zip(triple, ROUTES[:3], strict=True)).get(code, "other"),
                "qualified": qualified[i],
                "agreement": agree[i],
                "before": letters["baseline"][i],
                "source": letters["donor"][i],
            }


def transfer(rows):
    pairs = list(p.probes())
    check(len(rows) == 36 * 72, "Missing transfer")
    by = {}
    for i, r in enumerate(rows):
        check(
            (r["block"], r["id"]) == (i // 72, pairs[i % 72]["original"]["id"]),
            "Invalid transfer index",
        )
        for group, keep in (
            ("all", True),
            ("qualified", r["qualified"]),
            ("names", "/names/" in r["id"]),
            ("seals", "/seals/" in r["id"]),
        ):
            counts = by.setdefault(group, [dict.fromkeys(ROUTES, 0) for _ in range(36)])
            if keep:
                counts[r["block"]][r["route"]] += 1
    qualified = by["qualified"]
    # Exploratory. Which model prediction follows the transfer, even if it is wrong?
    conflict = [{"kept": 0, "copied": 0, "other": 0} for _ in range(36)]
    for r in rows:
        if r["before"] != r["source"] and "-" not in (r["before"], r["source"]):
            name = {r["before"]: "kept", r["source"]: "copied"}.get(r["code"], "other")
            conflict[r["block"]][name] += 1
    n = sum(qualified[0].values())
    hits = (
        [k for k in range(1, 34) if 2 * qualified[k]["lookup"] >= n] if n >= 12 else []
    )
    return {
        "by": by,
        "conflict": conflict,
        "n": n,
        "matches": sum(r["agreement"] for r in rows[:72]),
        "hits": hits,
        "prediction": bool(hits and 10 * qualified[-1]["donor"] >= 9 * n)
        if n >= 12
        else None,
    }


def constrained(rows):
    """Compare first-token decisions with a label-blind joint prediction."""
    import reconcile

    assignments = reconcile.groups(rows)
    before = {}
    after = {}
    for row in rows:
        k = row["id"]
        key, j = k.rsplit("/", 1)
        codes = assignments[key]["codes"]
        for dest, c in (
            (before, row["first"]),
            (after, codes[int(j)] if codes else "-"),
        ):
            dest[k] = classify(PANEL[k]["expected"], c, "stop")
    result = {}
    for v in p.VIEWS:
        base = split(before)[v]
        joint = split(after)[v]
        result[v] = {
            "base": rates(base),
            "joint": rates(joint),
            "change": paired(base, joint),
            "tied": [
                k
                for k, x in assignments.items()
                if not x["codes"] and k.split("/")[2] == v
            ],
        }
    return result
