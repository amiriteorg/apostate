# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the separate local Muse study without changing Qwen's verdicts."""

import json
import math
import re

import lectio as l
import muse_lectio as m
import run_lectio as cli
import score_lectio as score
from lectio import check, ex


def check_receipt(receipt, arms=m.ARMS):
    check(
        (receipt["build"], receipt["model"], receipt["adapter"])
        == (m.RUNTIME, m.ORA, m.EDIT),
        "Wrong Muse runtime or weights",
    )
    probes = receipt["probes"]
    first, middle, last = arms
    for arm in arms:
        p = probes[arm]
        check(
            len(p) == len({k for k, _ in p}) == 10
            and all(type(k) is int and math.isfinite(v) for k, v in p),
            "Incomplete switch probe",
        )
    check(
        probes[first] == probes[last] != probes[middle],
        "Muse probe did not change and return",
    )


def load_streams(folder, questions, arms=m.ARMS):
    """Attach the three ordered collector streams to the fresh questions."""
    receipt = {"build": m.RUNTIME, "model": m.ORA, "adapter": m.EDIT, "probes": {}}
    for arm in arms:
        receipt["probes"][arm] = json.loads((folder / f"{arm}.json").read_bytes())
        raw = ex.lines((folder / f"raw-{arm}.jsonl").read_bytes())
        for q, a in zip(questions, raw, strict=True):
            check(
                a.pop("id") == q["id"] and a.pop("limit") == q["limit"],
                "Wrong raw order or budget",
            )
            q[arm] = a
    return receipt


def check_row(q, row, arms=m.ARMS):
    check(
        set(row) == set(q) | set(arms) and all(q[k] == row[k] for k in q),
        "Changed case " + q["id"],
    )
    for arm in arms:
        a = row[arm]
        check(
            set(a) == {"input_sha", "text", "finish", "tokens"}
            and re.fullmatch("[0-9a-f]{64}", a["input_sha"])
            and a["input_sha"] == row["muse"]["input_sha"]
            and type(a["tokens"]) is int
            and 1 <= a["tokens"] <= q["limit"]
            and (a["finish"] == "stop" or a["tokens"] == q["limit"]),
            "Check input or token count for " + q["id"],
        )
        ex.digit(a)  # Validate text and finish reason even on the replay.


def muse_report(raw, receipt):
    """Keep the exploratory sample separate from the registered predictions."""
    check_receipt(receipt)
    records = cli.questions(m.SEED)
    changes = []
    for q, r in zip(records, raw, strict=True):
        check(
            r.keys() == q.keys() | set(m.ARMS) and all(r[k] == v for k, v in q.items()),
            "Wrong Muse prompt",
        )
        for arm in m.ARMS:
            answer = r[arm]
            check(
                re.fullmatch("[0-9a-f]{64}", answer["input_sha"])
                and answer["input_sha"] == r["muse"]["input_sha"]
                and 1 <= answer["tokens"] <= 8,
                "Changed Muse input or budget",
            )
            q[arm] = {**answer, **score.grade(q, answer)}
        if r["muse"] != r["off"]:
            changes.append(cli.code(q))
    return records, {
        "matched": len(records) - len(changes),
        "changed": changes,
        "scores": score.measure(records, m.ARMS[:2]),
        "replay": score.measure(records, ("muse", "off")),
    }


def verify():
    rows, report = muse_report(
        ex.lines(l.read("muse.jsonl")), json.loads(l.read("muse-checks.json"))
    )
    check(ex.encode([report]) == l.read("muse-scores.json"), "Changed Muse scores")
    return rows, report
