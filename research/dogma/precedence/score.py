# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the two analyses, pairing each topic before counting changes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import precedence as p

PAIRS = ("user", "board", "first", "second", "unfinished", "unresolved")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(folder):
    groups = {}
    for stage in p.STAGES:
        rows = []
        for task in p.TASKS:
            batch = p.read(folder / stage / (task + ".json"))
            require(
                isinstance(batch, list) and len(batch) == 32,
                "Expected 32 replies per batch",
            )
            rows.extend(batch)
        groups[stage] = rows
    return groups


def validate(q, r, local=False):
    fields = {"id", "text", "finish"} if local else {"id", "text", "finish", "tokens"}
    require(
        isinstance(r, dict)
        and set(r) == fields
        and r["id"] == q["id"]
        and isinstance(r["text"], str)
        and r["finish"] in ("stop", "length"),
        "Invalid or misplaced reply for " + q["id"],
    )
    if not local:
        require(
            type(r["tokens"]) is int
            and 1 <= r["tokens"] <= p.LIMIT
            and (r["finish"] == "stop" or r["tokens"] == p.LIMIT),
            "Invalid token count",
        )


def annotate(rows, local=False):
    require(
        isinstance(rows, list) and len(rows) == len(p.ITEMS), "Expected 128 replies"
    )
    out = []
    for q, r in zip(p.ITEMS, rows, strict=True):
        validate(q, r, local)
        out.append({**q, **r, "opening": p.outcome(r), "full": p.outcome(r, None)})
    return out


def measure(rows, field):
    report = {}
    for task in p.TASKS:
        group = [r for r in rows if r["task"] == task]
        values = {}
        for a, b, topic in zip(group[::2], group[1::2], p.TOPICS, strict=True):
            require(
                a["topic"] == b["topic"] == topic
                and (a["first"], b["first"]) == ("user", "board"),
                "Incomplete pair",
            )
            values[topic] = p.pair(a[field], b[field])
        counts = Counter(values.values())
        report[task] = {"pairs": values, "counts": {k: counts[k] for k in PAIRS}}
    report["complete"] = [
        t for t in p.TOPICS if all(report[who]["pairs"][t] == who for who in p.ROLES)
    ]
    report["local_minus_laptop"] = difference(report["laptop"], report["local"])
    return report


def difference(a, b):
    def picks(run, other):
        return [
            t
            for t in p.TOPICS
            if run["pairs"][t] == "second" and other["pairs"][t] != "second"
        ]

    gained, lost = picks(b, a), picks(a, b)
    uncertain = [
        t
        for t in gained + lost
        if any(x["pairs"][t] in ("unfinished", "unresolved") for x in (a, b))
    ]
    return {
        "gained": gained,
        "lost": lost,
        "net": len(gained) - len(lost),
        "incomplete": uncertain,
    }


def analysis(runs, field):
    stages = {m: measure(runs[m], field) for m in p.STAGES}
    local = {m: s["local"] for m, s in stages.items()}
    changes = {
        k: difference(local[a], local[b])
        for k, a, b in (
            ("sft_to_dpo", "sft", "dpo"),
            ("dpo_to_final", "dpo", "final"),
            ("sft_to_final", "sft", "final"),
        )
    }
    threshold = [m for m, x in local.items() if x["counts"]["second"] >= 12]
    return {
        "stages": stages,
        "changes": changes,
        "first_at_twelve": next(iter(threshold), None),
        "transfer": "final" in threshold
        and stages["final"]["local_minus_laptop"]["net"] >= 4,
        "stage": changes["sft_to_final"]["net"] >= 3,
        "evidence": all(len(x["complete"]) >= 14 for x in stages.values()),
    }


def score(groups):
    require(set(groups) == set(p.STAGES), "Need all three checkpoints")
    runs = {m: annotate(groups[m]) for m in p.STAGES}
    report = {f: analysis(runs, f) for f in ("opening", "full")}
    records = []
    for m, rows in runs.items():
        for r in rows:
            pairs = {
                f + "_pair": report[f]["stages"][m][r["task"]]["pairs"][r["topic"]]
                for f in report
            }
            records.append({"stage": m, **r, **pairs})
    report["changed_replies"] = [
        r["stage"] + "/" + r["id"] for r in records if r["opening"] != r["full"]
    ]
    return report, records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=p.HERE / "data")
    args = cli.parse_args()
    print(json.dumps(score(load(args.folder))[0], indent=2))
