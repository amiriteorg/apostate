# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the local recordings or score saved answers to the five questions per pair."""

import argparse
import json
from pathlib import Path

import parts_study as study
import verdict_report as base
from parts_study import ARMS, BLOCKS, HOSTS, VIEWS
from rerank import read

KEYS = study.numeric.KEYS
METHODS = (*VIEWS, "joined")


def check_inputs(variants):
    """Match the two digits in each pair to the two single questions."""
    first, second, direct, reverse, codes = (
        variants[i : i + 3] for i in range(0, 15, 3)
    )
    diff = [v for v in zip(*codes, strict=True) if len(set(v)) > 1]
    if diff != [(362, 425, 356)]:
        raise ValueError("Expected one change of code.")
    singles = first + second
    changes = [i for i, v in enumerate(zip(*singles, strict=True)) if len(set(v)) > 1]
    if len(changes) != 1 or len({v[changes[0]] for v in singles}) != 6:
        raise ValueError("Expected six distinct number tokens.")
    n = changes[0]
    for a, b, p, q in zip(first, second, direct, reverse, strict=True):
        if p != a[: n + 1] + [476, 220] + b[n:] or q != b[: n + 1] + [476, 220] + a[n:]:
            raise ValueError("Pair does not match the two singles.")


def audit(h, data, pieces, holdout=False):
    return base.audit_grid(
        data,
        pieces,
        study.identity(h, holdout),
        study.location(holdout),
        ARMS,
        study.MIXED,
        check_inputs,
        blocks=BLOCKS,
    )


def load(holdout=False):
    here = study.location(holdout)
    pieces = read(here / "pieces.json")
    return {h: audit(h, read(here / (h + ".json")), pieces, holdout) for h in HOSTS}


def label(reply):
    if reply.get("status") in ("incomplete", "empty", "blocked"):
        return reply["status"]
    if reply["limited"]:
        return "cut"
    text = reply["text"].strip()
    return text if text in KEYS else "format"


def join(a, b):
    if a not in ("YES", "NO") or b not in ("YES", "NO"):
        return "abstain"
    return a if a == b else "UNKNOWN"


def keys(case, letter):
    a, b = (
        "YES" if study.numeric.satisfies(case, n) else "NO"
        for n in case["options"][letter]
    )
    return {"first": a, "second": b, **dict.fromkeys(METHODS[2:], join(a, b))}


def outcome(answer, key):
    if answer not in KEYS:
        return "unscored"
    return "correct" if answer == key else "wrong"


def matrix(items):
    counts = {
        state: {"both": 0, "wrong": 0, "unscored": 0}
        for state in ("correct", "wrong", "unscored")
    }
    for item in items:
        counts[item["direct"]][item["singles"]] += 1
    return counts


def changes(items, method, baseline="pair"):
    events = {"gains": [], "losses": [], "flips": []}
    delta = {}
    for ident, item in items.items():
        labels = item["labels"]
        old, new = labels[baseline], labels[method]
        key = item["keys"]["pair"]
        claim = ident.split("-")[0]
        delta[claim] = delta.get(claim, 0) + (new == key) - (old == key)
        if old != new:
            if old in KEYS and new in KEYS:
                events["flips"].append(ident)
            if new == key or old == key:
                events["gains" if new == key else "losses"].append(ident)
    for n, d in delta.items():
        kind = "improved" if d > 0 else "harmed" if d < 0 else "tied"
        events.setdefault(kind, []).append(int(n))
    for k in ("improved", "harmed", "tied"):
        events.setdefault(k, [])
    return events


def score(cases, rows):
    items = {}
    totals = {
        v: {k: dict.fromkeys(("correct", "wrong", "unscored"), 0) for k in KEYS}
        for v in METHODS
    }
    events = {
        name: []
        for name in ("miss", "both_orders", "fixed", "missing_reverse", "lucky")
    }
    for i, (case, row) in enumerate(zip(cases, rows, strict=True), 1):
        called = dict(zip(ARMS, map(label, row), strict=True))
        for letter in "ABC":
            ident = f"{i}-{letter}"
            expected = keys(case, letter)
            labels = {v: called[v + "-" + letter] for v in VIEWS}
            labels["joined"] = join(labels["first"], labels["second"])
            status = {v: outcome(labels[v], expected[v]) for v in METHODS}
            for v, s in status.items():
                totals[v][expected[v]][s] += 1
            single = (status["first"], status["second"])
            singles = (
                "unscored"
                if "unscored" in single
                else "wrong"
                if "wrong" in single
                else "both"
            )
            items[ident] = {
                "labels": labels,
                "keys": expected,
                "singles": singles,
                "direct": status["pair"],
            }
            if singles == "both" and status["pair"] == "wrong":
                events["miss"].append(ident)
                kind = {
                    "wrong": "both_orders",
                    "correct": "fixed",
                    "unscored": "missing_reverse",
                }[status["reverse"]]
                events[kind].append(ident)
            if status["joined"] == "correct" and single == ("wrong", "wrong"):
                events["lucky"].append(ident)
    return {
        "items": items,
        "totals": totals,
        "events": events,
        "matrix": matrix(items.values()),
        "no": matrix(x for x in items.values() if x["keys"]["pair"] == "NO"),
        "changes": {v: changes(items, v) for v in ("reverse", "code", "joined")},
    }


def follow(ask, order="pair"):
    """Request only the views needed for the decision. No key or reference labels."""
    if order not in ("pair", "reverse"):
        raise ValueError("Choose pair or reverse.")
    answer = ask(order)
    if answer != "UNKNOWN":
        return answer
    first, second = ("first", "second") if order == "pair" else ("second", "first")
    value = ask(first)
    if value in ("YES", "NO") and ask(second) == value:
        return value
    return answer


def trace(labels, order):
    asked = []

    def ask(view):
        asked.append(view)
        return labels[view]

    answer = follow(ask, order)
    return answer, asked


def replay(items, order, lengths=None):
    """Simulate the extra calls on stored replies, in the order actually needed."""
    rows = {}
    calls = 0
    tokens = 0
    errors = []
    for ident, item in items.items():
        labels = item["labels"]
        answer, asked = trace(labels, order)
        calls += len(asked)
        if lengths is not None:
            tokens += sum(lengths[ident][v] for v in asked)
        key = item["keys"]["pair"]
        if answer != labels[order] and answer != key:
            errors.append(ident)
        rows[ident] = {**item, "labels": {**labels, "follow": answer}}
    return {
        "labels": {i: x["labels"]["follow"] for i, x in rows.items()},
        "correct": sum(
            x["labels"]["follow"] == x["keys"]["pair"] for x in rows.values()
        ),
        "calls": calls,
        "tokens": None if lengths is None else tokens,
        "new_errors": errors,
        **changes(rows, "follow", order),
    }


def summary(cases, rows, data=None):
    s = score(cases, rows)
    lengths = None
    if data is not None:
        groups = [(g, i) for g in data["groups"] for i in range(len(g[ARMS[0]]))]
        lengths = {
            f"{n}-{k}": {v: len(g[v + "-" + k][i]) for v in VIEWS}
            for n, (g, i) in enumerate(groups, 1)
            for k in "ABC"
        }
    s["follow"] = {v: replay(s["items"], v, lengths) for v in ("pair", "reverse")}
    if data is None:
        return {**s, "controls": "unverified"}
    misses = base.check_repeats(data, ARMS, blocks=BLOCKS)
    tokens = {
        v: sum(
            len(ids) for g in data["groups"] for k in "ABC" for ids in g[v + "-" + k]
        )
        for v in VIEWS
    }
    return {**s, "misses": misses, "stable": not misses, "tokens": tokens}


def shared(hosts):
    cpu, gpu, small = (hosts[h] for h in HOSTS)
    if not cpu["stable"] or not gpu["stable"]:
        return None

    def matches(other, ident):
        if not other["stable"] or ident not in other["events"]["both_orders"]:
            return False
        return all(
            other["items"][ident]["labels"][v] == cpu["items"][ident]["labels"][v]
            for v in ("pair", "reverse")
        )

    return {
        i: matches(small, i) if small["stable"] else None
        for i in cpu["events"]["both_orders"]
        if matches(gpu, i)
    }


def decision(hosts):
    """A check on one checkpoint requires shared gains and no new wrong definite answers."""
    cpu, gpu, small = (hosts[h] for h in HOSTS)

    def clean(run):
        return run["stable"] and all(
            not v["new_errors"] and len(v["improved"]) > len(v["harmed"])
            for v in run["follow"].values()
        )

    def gains(run):
        return set.intersection(*(set(v["gains"]) for v in run["follow"].values()))

    common = sorted(gains(cpu) & gains(gpu)) if cpu["stable"] and gpu["stable"] else []
    return {
        "shared_gains": common,
        "4b": clean(cpu) and clean(gpu) and bool(common),
        "small": clean(small) and bool(gains(small)),
    }


def report(records=None, holdout=False):
    if records is None:
        records = load(holdout)
    hosts = {
        h: summary(study.examples(holdout), base.pairs(records[h], ARMS), records[h])
        for h in HOSTS
    }
    return {
        "hosts": hosts,
        "shared": shared(hosts),
        "decision": decision(hosts) if holdout else None,
    }


def examples(holdout=False):
    """Each external prompt has an ID in acquisition order and one expected answer."""
    cases = study.examples(holdout)
    prefix = "parts-test" if holdout else "parts"
    for arm in ARMS:
        view, letter = arm.split("-")
        for i, c in enumerate(cases, 1):
            ident = f"{prefix}-{i:02d}"
            yield {
                "id": f"{ident}-{arm.lower()}",
                "case_id": ident,
                "protocol": study.SCHEMA,
                "row": i,
                "view": view,
                "letter": letter,
                "system": study.runner.SYSTEM,
                "prompt": study.question(c, view, letter),
                "expected": keys(c, letter)[view],
            }


def imported(path, holdout=False):
    return base.read_rows(path, list(examples(holdout)), len(study.examples(holdout)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--replies", type=Path)
    source.add_argument(
        "--tokenizers", nargs=2, type=Path, metavar=("QWEN_4B", "QWEN_1_7B")
    )
    p.add_argument(
        "--holdout", action="store_true", help="Use the fresh follow-up set."
    )
    args = p.parse_args()
    if args.replies:
        result = summary(
            study.examples(args.holdout), imported(args.replies, args.holdout)
        )
    else:
        data = load(args.holdout)
        if args.tokenizers:
            base.check_tokenizers(
                args.tokenizers,
                data,
                study,
                cases=study.examples(args.holdout),
                here=study.location(args.holdout),
            )
        result = report(data, args.holdout)
    print(json.dumps(result, indent=2))
