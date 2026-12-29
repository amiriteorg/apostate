# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check whether each judgment stays with its number when either order changes."""

import argparse
import json
from pathlib import Path

import labels_study as study
import once_report as prior
import verdict_report as base
from labels_study import ARMS, BLOCKS, HERE, HOSTS, METHODS, VIEWS
from rerank import read

LABELS = VIEWS[2:]
KEYS = prior.parts.KEYS


def parse(case, k, view, reply):
    """Return judgments in the original value order. Never consult the claim or key."""
    if reply.get("status") or reply["limited"]:
        return None
    values = study.order(case, view, k)
    if view.startswith("plain"):
        words = prior.parse(reply)
    else:
        bits = reply["text"].strip().split(" ")
        if (
            len(bits) != 4
            or bits[::2] != list(map(str, values))
            or not all(w in prior.BINARY for w in bits[1::2])
        ):
            return None
        words = bits[1::2]
    if words and values != case["options"][k]:
        return words[::-1]
    return words


def consensus(words):
    """Require the same two judgments on all four valid labelled calls."""
    first = words["label"]
    return first if first and all(words[v] == first for v in LABELS) else None


def target(case, k):
    return [
        "YES" if study.prior.parts.numeric.satisfies(case, n) else "NO"
        for n in case["options"][k]
    ]


def expected(case, k, view):
    order = study.order(case, view, k)
    answers = target(case, k)
    if order != case["options"][k]:
        answers.reverse()
    if view.startswith("plain"):
        return " ".join(answers)
    return " ".join(f"{n} {a}" for n, a in zip(order, answers, strict=True))


def examples():
    cases = study.examples()
    for arm in ARMS:
        view, k = arm.split("-")
        for i, c in enumerate(cases, 1):
            ident = f"labels-{i:02d}"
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
    """Each horizontal or vertical step in the four questions swaps two digits."""

    def edits(a, b):
        return [(i, x, y) for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]

    for p, q, a, b, x, y in zip(
        *(variants[i : i + 3] for i in range(0, len(ARMS), 3)), strict=True
    ):
        note = edits(p, q)
        labels = edits(a, x)
        if (
            len(note) != 2
            or len(labels) != 2
            or note[0][1:] != note[1][1:][::-1]
            or note != edits(a, y)
            or note != edits(x, b)
            or labels != edits(y, b)
            or [e[1:] for e in note] != [e[1:] for e in labels]
            or note[-1][0] >= labels[0][0]
            or p[: note[-1][0] + 1] != a[: note[-1][0] + 1]
        ):
            raise ValueError("The note and response template must swap separately.")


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


def totals(items):
    def exact(i, view):
        return items[i]["words"][view] == items[i]["target"]

    def verdict(i, view):
        return prior.verdict(items[i]["words"][view])

    mixed = [i for i, t in items.items() if t["key"] == "UNKNOWN"]
    result = {"mixed": mixed}
    for m in METHODS:
        views = m, m + "_rev"
        good = [i for i in items if all(exact(i, v) for v in views)]
        result[m] = {"both": good, "mixed": [i for i in good if i in mixed]}
        for v in views:
            before = v.replace(m, "plain")
            invalid = [i for i, t in items.items() if t["words"][v] is None]
            errors = [
                i
                for i, t in items.items()
                if verdict(i, v) in prior.BINARY
                and verdict(i, v) not in (t["key"], verdict(i, before))
            ]
            result[m][v] = {
                "verdict": sum(verdict(i, v) == t["key"] for i, t in items.items()),
                "exact": sum(exact(i, v) for i in items),
                "invalid": invalid,
                "new_errors": errors,
                **{
                    name: sum(t["cost"][v][name] for t in items.values())
                    for name in next(iter(items.values()))["cost"][v]
                },
            }
    stable = [i for i, t in items.items() if consensus(t["words"])]
    result["four"] = {
        "stable": stable,
        "exact": [i for i in stable if exact(i, "label")],
        "wrong": [i for i in stable if not exact(i, "label")],
        "mixed": [i for i in stable if i in mixed and exact(i, "label")],
    }
    # Compare changing just one order, without counting invalid outputs as disagreement.
    for name, pairs in (
        ("note", (("label", "cross_rev"), ("cross", "label_rev"))),
        ("request", (("label", "cross"), ("label_rev", "cross_rev"))),
    ):
        edges = [
            (t["words"][a], t["words"][b])
            for t in items.values()
            for a, b in pairs
            if t["words"][a] and t["words"][b]
        ]
        result[name] = {"valid": len(edges), "changed": sum(a != b for a, b in edges)}
    return result


def summary(cases, rows, data=None):
    n = len(cases) // 2
    if not n or len(cases) != n * 2:
        raise ValueError("Expected both the original and shifted claims.")
    lengths = (
        [None] * len(cases)
        if data is None
        else [
            {a: len(g[a][i]) for a in ARMS}
            for g in data["groups"]
            for i in range(len(g[ARMS[0]]))
        ]
    )
    items = {}
    for i, (c, row, sizes) in enumerate(zip(cases, rows, lengths, strict=True), 1):
        raw = dict(zip(ARMS, row, strict=True))
        for k in "ABC":
            replies = {v: raw[v + "-" + k] for v in VIEWS}
            words = {v: parse(c, k, v, r) for v, r in replies.items()}
            truth = target(c, k)
            cost = {
                v: {"calls": 1}
                if sizes is None
                else {"calls": 1, "input": sizes[v + "-" + k], "output": len(r["ids"])}
                for v, r in replies.items()
            }
            items[f"{i}-{k}"] = {
                "target": truth,
                "key": prior.verdict(truth),
                "words": words,
                "cost": cost,
            }
    ids = list(items)
    return {
        "items": items,
        "original": totals({i: items[i] for i in ids[: 3 * n]}),
        "shifted": totals({i: items[i] for i in ids[3 * n :]}),
        "misses": base.check_repeats(data, ARMS, blocks=BLOCKS) if data else None,
    }


def passes(host):
    if host["misses"] != []:
        return False
    for group in ("original", "shifted"):
        s = host[group]
        if (
            len(s["label"]["both"]) <= len(s["plain"]["both"])
            or len(s["label"]["mixed"]) <= len(s["plain"]["mixed"])
            or not s["four"]["mixed"]
        ):
            return False
        for suffix in ("", "_rev"):
            a, b = s["plain"]["plain" + suffix], s["label"]["label" + suffix]
            if b["verdict"] < a["verdict"] or b["new_errors"]:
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
