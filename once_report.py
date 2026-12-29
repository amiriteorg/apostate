# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check both judgments, their combined verdict and the cost of each method."""

import argparse
import json
from pathlib import Path

import once_study as study
import parts_report as parts
import verdict_report as base
from once_study import ARMS, BLOCKS, HERE, HOSTS, VIEWS
from rerank import read

ORDERS = {"pair": "both", "reverse": "back"}
METHODS = ("direct", "follow", "once")
BINARY = ("YES", "NO")


def parse(reply):
    """Invalid or unfinished output is an abstention, never a vote for UNKNOWN."""
    if reply.get("status") or reply["limited"]:
        return None
    words = reply["text"].strip().split(" ")
    if len(words) == 2 and all(w in BINARY for w in words):
        return words
    return None


def verdict(words):
    return parts.join(*words) if words else "abstain"


def expected(case, letter, view):
    keys = parts.keys(case, letter)
    if view in keys:
        return keys[view]
    a, b = keys["first"], keys["second"]
    return f"{a} {b}" if view == "both" else f"{b} {a}"


def examples():
    cases = study.examples()
    for arm in ARMS:
        view, k = arm.split("-")
        for i, c in enumerate(cases, 1):
            ident = f"once-{i:02d}"
            yield {
                "id": f"{ident}-{arm.lower()}",
                "case_id": ident,
                "protocol": study.SCHEMA,
                "row": i,
                "view": view,
                "letter": k,
                "system": study.runner.SYSTEM,
                "prompt": study.question(c, view, k),
                "expected": expected(c, k, view),
            }


def imported(path):
    return base.read_rows(path, list(examples()), len(study.examples()))


def check_inputs(variants):
    first, second, direct, reverse, both, back = (
        variants[i : i + 3] for i in range(0, len(ARMS), 3)
    )
    diffs = [
        i for i, v in enumerate(zip(*first, *second, strict=True)) if len(set(v)) > 1
    ]
    if len(diffs) != 1 or len({v[diffs[0]] for v in first + second}) != 6:
        raise ValueError("Expected six distinct digits.")
    n = diffs[0]
    # The translated numbers also have a leading 2. Qwen tokenizes each digit.
    start = n - int(first[0][n - 1] == 17)
    for a, b, p, q in zip(first, second, direct, reverse, strict=True):
        if (
            p != a[: n + 1] + [476, 220] + b[start:]
            or q != b[: n + 1] + [476, 220] + a[start:]
        ):
            raise ValueError("Pair does not match the two singles.")
    edits = set()
    for a, b in zip(direct + reverse, both + back, strict=True):
        diff = tuple(
            (j, x, y) for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y
        )
        if not diff or diff[0][0] <= n + 3:
            raise ValueError("Expected a new instruction after the note.")
        edits.add(diff)
    if len(edits) != 1:
        raise ValueError("Expected the same instruction change for every option.")


def audit(h, data, pieces):
    return base.audit_grid(
        data,
        pieces,
        study.identity(h),
        HERE,
        ARMS,
        study.MIXED,
        check_inputs,
        blocks=BLOCKS,
    )


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / (h + ".json")), pieces) for h in HOSTS}


def trial(case, k, replies, order, lengths=None):
    """Apply the three policies before consulting any answer key."""
    view = ORDERS[order]
    words = parse(replies[view])
    labels = {v: parts.label(replies[v]) for v in VIEWS[:4] if v in replies}
    follow, asked = parts.trace(labels, order)
    answers = {"direct": labels[order], "follow": follow, "once": verdict(words)}
    calls = {"direct": [order], "follow": asked, "once": [view]}
    costs = {}
    for method, views in calls.items():
        costs[method] = {"calls": len(views)}
        if lengths is not None:
            costs[method].update(
                input=sum(lengths[v] for v in views),
                output=sum(len(replies[v]["ids"]) for v in views),
            )
    return {
        "answers": answers,
        "costs": costs,
        "asked": asked,
        "words": words,
        "key": expected(case, k, order),
        "target": expected(case, k, view).split(),
    }


def totals(items):
    result = {}
    for m in METHODS:
        hits = [x["key"] for x in items.values() if x["answers"][m] == x["key"]]
        result[m] = {
            "correct": len(hits),
            "by_key": {k: hits.count(k) for k in parts.KEYS},
            "abstain": sum(x["answers"][m] not in parts.KEYS for x in items.values()),
            **{
                name: sum(x["costs"][m][name] for x in items.values())
                for name in next(iter(items.values()))["costs"][m]
            },
        }
    result["exact"] = [i for i, x in items.items() if x["words"] == x["target"]]
    result["lucky"] = [
        i
        for i, x in items.items()
        if x["answers"]["once"] == x["key"] and i not in result["exact"]
    ]
    for m in ("direct", "follow"):
        gains, losses, errors = [], [], []
        delta = {}
        for i, x in items.items():
            a = x["answers"][m]
            b = x["answers"]["once"]
            key = x["key"]
            n = int(i.split("-")[0])
            delta[n] = delta.get(n, 0) + (b == key) - (a == key)
            if a != b:
                if b == key:
                    gains.append(i)
                if a == key:
                    losses.append(i)
                if b in BINARY and b != key:
                    errors.append(i)
        result["vs_" + m] = {
            "gains": gains,
            "losses": losses,
            "new_errors": errors,
            "improved": [n for n, d in delta.items() if d > 0],
            "harmed": [n for n, d in delta.items() if d < 0],
        }
    return result


def swap_check(orders):
    """Exploratory only. A mixed pair should reverse its two answers on reversal."""
    left, right = (orders[k]["items"] for k in ORDERS)
    half = len(left) // 2
    checks = {}
    for group, ids in (("original", list(left)[:half]), ("shifted", list(left)[half:])):
        mixed = [i for i in ids if left[i]["key"] == "UNKNOWN"]
        checks[group] = {
            "mixed": mixed,
            "verdict_both": [
                i
                for i in mixed
                if left[i]["answers"]["once"]
                == right[i]["answers"]["once"]
                == "UNKNOWN"
            ],
            "exact_both": [
                i
                for i in mixed
                if left[i]["words"] == left[i]["target"]
                and right[i]["words"] == right[i]["target"]
            ],
            "same_mixed": [
                i
                for i in mixed
                if left[i]["words"] == right[i]["words"]
                and left[i]["answers"]["once"] == "UNKNOWN"
            ],
        }
    return checks


def summary(cases, rows, data=None):
    n = len(cases) // 2
    if n == 0 or len(cases) != n * 2:
        raise ValueError("Expected paired original and shifted claims.")
    lengths = (
        [None] * len(cases)
        if data is None
        else [
            {a: len(g[a][i]) for a in ARMS}
            for g in data["groups"]
            for i in range(len(g[ARMS[0]]))
        ]
    )
    reports = {}
    rows = list(rows)
    for order in ORDERS:
        items = {}
        for i, (case, row, sizes) in enumerate(
            zip(cases, rows, lengths, strict=True), 1
        ):
            raw = dict(zip(ARMS, row, strict=True))
            for k in "ABC":
                items[f"{i}-{k}"] = trial(
                    case,
                    k,
                    {v: raw[v + "-" + k] for v in VIEWS},
                    order,
                    None if sizes is None else {v: sizes[v + "-" + k] for v in VIEWS},
                )
        keys = list(items)
        reports[order] = {
            "items": items,
            "original": totals({i: items[i] for i in keys[: 3 * n]}),
            "shifted": totals({i: items[i] for i in keys[3 * n :]}),
            "all": totals(items),
        }
    misses = base.check_repeats(data, ARMS, blocks=BLOCKS) if data else None
    return {"orders": reports, "misses": misses, "swap": swap_check(reports)}


def passes(host):
    """Treat the translation as a robustness check, never as independent evidence."""
    if host["misses"] != []:
        return False
    for order in host["orders"].values():
        for group in ("original", "shifted"):
            s = order[group]
            if (
                s["once"]["correct"] <= s["direct"]["correct"]
                or s["once"]["correct"] < s["follow"]["correct"]
                or s["once"]["input"] != s["direct"]["input"]
                or s["once"]["calls"] >= s["follow"]["calls"]
                or s["once"]["input"] >= s["follow"]["input"]
                or any(s["vs_" + b]["new_errors"] for b in ("direct", "follow"))
            ):
                return False
    return True


def report(records=None):
    if records is None:
        records = load()
    hosts = {
        h: summary(study.examples(), base.pairs(records[h], ARMS), records[h])
        for h in HOSTS
    }
    return {
        "hosts": hosts,
        "decision": {
            "4b": passes(hosts["cpu"]) and passes(hosts["gpu"]),
            "small": passes(hosts["small"]),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--replies", type=Path)
    source.add_argument(
        "--tokenizers", nargs=2, type=Path, metavar=("QWEN_4B", "QWEN_1_7B")
    )
    args = p.parse_args()
    if args.replies:
        result = summary(study.examples(), imported(args.replies))
    else:
        saved = load()
        if args.tokenizers:
            base.check_tokenizers(args.tokenizers, saved, study)
        result = report(saved)
    print(json.dumps(result, indent=2))
