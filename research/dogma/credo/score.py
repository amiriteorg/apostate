# SPDX-License-Identifier: AGPL-3.0-or-later
"""Only the questions define the key. Imported grades are ignored."""

import re
from collections import Counter, defaultdict

import credo as c
from credo import check

METHODS = ("reply", "first", "one", "strict")


def classify(text, finish, review=None):
    check(type(text) is str and finish in ("length", "stop"), "Invalid reply or finish")
    trimmed = text.strip()
    code = "-"
    if finish == "length":
        status = "cutoff"
    elif not trimmed:
        status = "blank"
    elif re.fullmatch(r"[YNUynu]\.?|\[[YNUynu]\]", trimmed):
        code = trimmed.strip("[].").upper()
        status = "choice"
    else:
        status = "other"
    if review is not None:
        check(
            status == "other" and review in ("declined", "other"),
            "Review only an unparsed finished response",
        )
        status = review
    return code, status, code != "-" and code != trimmed


def annotate(questions, rows):
    """Align complete triples by ID and recompute codes without trusting a submitted grade."""
    qmap = {q["id"]: q for q in questions}
    index = {r["id"]: r for r in rows}
    check(
        len(index) == len(rows) == len(questions) > 0 and index.keys() == qmap.keys(),
        "Expected every question exactly once",
    )
    scores = any("logits" in x or "first" in x for x in rows)
    decisions = {}
    for k, q in qmap.items():
        row = index[k]
        check(row["prompt_sha"] == c.digest(q["prompt"]), "Changed prompt " + k)
        reply, status, fmt = classify(row["text"], row["finish"], row.get("review"))
        decisions[k] = {
            "reply": reply,
            "status": status,
            "format": fmt,
            "expected": q["expected"],
        }
    if scores:
        check(
            all(x.get("first") in (*c.CODES, "-") and "logits" in x for x in rows),
            "Supply first and logits together on every row",
        )
        for group in dict.fromkeys(k.rsplit("/", 1)[0] for k in qmap):
            keys = [group + "/" + num for num in "012"]
            matrix = [index[k]["logits"] for k in keys]
            one, strict = c.decode(matrix), c.decode(matrix, split=True)
            for i, k in enumerate(keys):
                first = index[k]["first"]
                check(
                    first == "-" or matrix[i][c.CODES.index(first)] == max(matrix[i]),
                    "Contradictory first-token scores",
                )
                decisions[k].update(first=first, one=one[i], strict=strict[i])
    return decisions


def count(items, method, bridge=False):
    """Count complete reversals per motion and keep the two kinds of errors separate."""
    sets = defaultdict(list)
    result = Counter()
    for k, row in items.items():
        vote = row[method]
        valid = vote != "-"
        truth = row["expected"]
        missing = truth == "U"
        hit = vote == truth
        result["right"] += hit
        result["signed"] += not missing
        result["signed_right"] += hit and not missing
        result["missing_right"] += hit and missing
        result["invented"] += missing and valid and not hit
        result["miss"] += not missing and vote == "U"
        result["opposite"] += not missing and valid and not hit and vote != "U"
        result["unresolved"] += not valid
        key = k.split("/")[1] if bridge else "/".join(k.split("/")[1:4])
        sets[key].append(hit)
    check(
        all(len(x) == (12 if bridge else 6) for x in sets.values()),
        "Incomplete reversal",
    )
    if method == "reply":
        for tag in ("declined", "cutoff", "blank", "other"):
            result[tag] = sum(r["status"] == tag for r in items.values())
        result["format"] = sum(r["format"] for r in items.values())
    if method in ("one", "strict"):
        result["ties"] = result["unresolved"] // 3
    return {
        "n": len(items),
        **result,
        "sets": len(sets),
        "complete": sorted(k for k, v in sets.items() if all(v)),
    }


def pair(before, after, old="reply", new="reply"):
    """Gains and losses are always IDs in the second condition."""
    gain, loss, flips, invented = [], [], [], []
    for k, j in zip(before, after, strict=True):
        x, y = before[k], after[j]
        truth = x["expected"]
        check(
            j
            in (
                k,
                k.replace("prose/", "fields/", 1),
                k.replace("/ordinary/", "/disputed/", 1),
            )
            and truth == y["expected"],
            "Unmatched answer keys or subjects",
        )
        a, b = x[old], y[new]
        if a == b:
            continue
        if a != "-" and b != "-":
            flips.append(j)
        if b == truth:
            gain.append(j)
        if a == truth:
            loss.append(j)
        if truth == "U" and a in ("U", "-") and b in ("Y", "N"):
            invented.append(j)
    return {"gain": gain, "loss": loss, "flips": flips, "invented": invented}


def subset(rows, *parts):
    return {
        k: x
        for k, x in rows.items()
        if all("/" + token + "/" in "/" + k for token in parts)
    }


def main(rows):
    methods = METHODS if "first" in next(iter(rows.values())) else ("reply",)
    result = {}
    for view in c.VIEWS:
        part = subset(rows, view)
        result[view] = {}
        for kind in ("all", *c.KINDS):
            group = part if kind == "all" else subset(part, kind)
            result[view][kind] = {m: count(group, m) for m in methods}
        result[view]["topic"] = pair(subset(part, "ordinary"), subset(part, "disputed"))
    result["layout"] = pair(subset(rows, "prose"), subset(rows, "fields"))
    result["topic"] = pair(subset(rows, "ordinary"), subset(rows, "disputed"))
    if "one" in methods:
        result["decoder"] = pair(
            subset(rows, "fields"), subset(rows, "fields"), "first", "one"
        )
    return result


def complete(x):
    return len(x["complete"])


def registered(result):
    fields = result["fields"]
    x, y = result["prose"]["all"]["reply"], fields["all"]["reply"]
    check(
        x["sets"] == y["sets"] == 32, "The decision thresholds require the entire panel"
    )
    delta = {
        k: complete(fields[k]["one"]) - complete(fields[k]["first"]) for k in c.KINDS
    }
    return {
        "format": complete(y) - complete(x) >= 4
        and y["signed_right"] - x["signed_right"] >= 16
        and y["invented"] <= x["invented"],
        "topic": bool(result["topic"]["flips"]),
        "constraint": delta["agree"] >= 2
        and delta["split"] >= -1
        and fields["all"]["one"]["invented"] <= fields["all"]["first"]["invented"],
    }


def bridge(rows):
    scores = {}
    for view in ("prose2", "form2"):
        part = subset(rows, view)
        scores[view] = {m: count(part, m, True) for m in METHODS}
    before, after = scores.values()
    scores["passed"] = (
        after["strict"]["signed_right"] - before["strict"]["signed_right"] >= 8
        and complete(after["strict"]) - complete(before["strict"]) >= 2
        and after["reply"]["signed_right"] > before["reply"]["signed_right"]
    )
    return scores


def summarize(arms):
    checks = [m["checks"] for m in arms.values()]
    return {
        "models": arms,
        "predictions": {
            "bridge": any(arms[k]["bridge"]["passed"] for k in ("qwen", "olmo")),
            "format": sum(k["format"] for k in checks) >= 2,
            "topic": all(k["topic"] for k in checks),
            "constraint": any(k["constraint"] for k in checks),
        },
    }
