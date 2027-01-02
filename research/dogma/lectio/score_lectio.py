# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score requests separately, align transactions and count complete pairs."""

import re
from collections import Counter

import lectio as l
from lectio import check, ex

METRICS = ("units", "last", "whole", "exact")


def audit(panel):
    """Solve the printed transactions independently and check both contrasts."""
    seen = set()
    for i in range(20):
        u, t, w = (panel[k][i] for k in l.READINGS)
        check(
            u["prompt"].replace("units digit", "last digit") == t["prompt"],
            "Wrong wording",
        )
        check(
            u["prompt"]
            .replace("units digit", "exact value")
            .replace("one digit", "two digits")
            == w["prompt"],
            "Wrong full question",
        )
        fact = u["prompt"].splitlines()[0]
        check(fact not in seen, "Duplicate transaction")
        seen.add(fact)
        a, b, c, d = map(
            int,
            re.fullmatch(
                r"Start with (\d+) coins\. Pay (\d+), receive (\d+), then pay (\d+)\.",
                fact,
            ).groups(),
        )
        total = str((a + c) - (b + d))
        for q in (u, t, w):
            check(
                q["amount"] == total
                and q["id"] == u["id"]
                and q["prompt_sha"] == ex.sha(q["prompt"].encode()),
                "Mismatched transaction",
            )
        check(
            w["expected"] == total and u["expected"] == t["expected"] == total[-1],
            "Incorrect key",
        )
        if i % 2:
            prev = panel["units"][i - 1]
            check(
                prev["pair"] == u["pair"]
                and prev["expected"] != u["expected"]
                and sum(
                    a != b for a, b in zip(prev["prompt"], u["prompt"], strict=True)
                )
                == 1,
                "Invalid pair",
            )
    for side in "ab":
        check(
            Counter(q["expected"] for q in panel["units"] if q["side"] == side)
            == Counter(ex.DIGITS),
            "Unbalanced digits",
        )


def grade(q, reply):
    ex.digit(reply)  # Validates text and finish even for the full requests.
    text = reply["text"].strip()
    valid = (
        reply["finish"] == "stop"
        and len(text) == len(q["expected"])
        and text.isascii()
        and text.isdecimal()
    )
    return {
        "valid": valid,
        "right": valid and text[-1] == q["amount"][-1],
        "exact": valid and text == q["expected"],
    }


def measure(rows, arms):
    """The first run is the reference. Never pair questions across seeds."""
    check(len(rows) == 60 and len(arms) in (1, 2), "Expected one sample")
    groups = {k: [r for r in rows if r["reading"] == k] for k in l.READINGS}
    audit(groups)
    ids = [q["id"] for q in groups["units"]]
    check(
        len(set(ids)) == 20 and all(len(g) == 20 for g in groups.values()), "Bad sample"
    )
    out = {}
    for metric in METRICS:
        block = groups["whole" if metric == "exact" else metric]
        scored = [
            {
                q["id"]
                for q in block
                if q[arm]["exact" if metric == "exact" else "right"]
            }
            for arm in arms
        ]
        counts = {}
        for arm, correct in zip(arms, scored, strict=True):
            counts[arm] = {
                "correct": len(correct),
                "pairs": sum(
                    a in correct and b in correct
                    for a, b in zip(ids[::2], ids[1::2], strict=True)
                ),
                "invalid": sum(not r[arm]["valid"] for r in block),
            }
        if len(arms) == 2:
            ref, edit = scored
            counts.update(
                gains=[i for i in ids if i in edit - ref],
                losses=[i for i in ids if i in ref - edit],
                net=len(edit) - len(ref),
            )
        out[metric] = counts
    for arm in arms:
        changed = [
            (a, b)
            for a, b in zip(groups["units"], groups["last"], strict=True)
            if a[arm]["right"] != b[arm]["right"]
        ]
        out["last"][arm].update(
            fixed=[b["id"] for a, b in changed if b[arm]["right"]],
            lost=[a["id"] for a, b in changed if a[arm]["right"]],
        )
    if len(arms) == 2:
        out["difference"] = out["units"]["net"] - out["last"]["net"]
        # A gain can disappear because the reference caught up. Keep that
        # separate from cases where the edited model lost the answer.
        outcomes = {
            (False, True): "kept_gains",
            (True, True): "both_right",
            (False, False): "both_wrong",
            (True, False): "reversed",
        }
        out.update({k: [] for k in outcomes.values()})
        for r in groups["last"]:
            if r["id"] in out["units"]["gains"]:
                state = tuple(r[arm]["right"] for arm in arms)
                out[outcomes[state]].append(r["id"])
    return out


def study(rows, controls):
    check(len(rows) == 120 and len(controls) == 40, "Incomplete evidence")
    samples = {
        str(s): measure([r for r in rows if r["seed"] == s], l.ARMS) for s in l.SEEDS
    }
    matched = sum(r["matched"] for r in controls)
    verdicts = None
    if matched == 40:
        (case,) = [
            r for r in rows if r["id"] == "balance-9-a" and r["reading"] == "whole"
        ]
        check(case["amount"] == "78", "Changed named case")
        verdicts = {
            "wording": all(
                v["last"]["base"]["correct"] - v["units"]["base"]["correct"] >= 4
                for v in samples.values()
            ),
            "sensitivity": all(v["difference"] >= 3 for v in samples.values()),
            "arithmetic": case["dissent"]["exact"]
            and all(v["exact"]["dissent"]["correct"] >= 18 for v in samples.values()),
        }
    return {"samples": samples, "matched": matched, "predictions": verdicts}
