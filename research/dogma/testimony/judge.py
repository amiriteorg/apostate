# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prepare a condition-blind writing review and score the two studies offline."""

import hashlib
import json
import sys
from pathlib import Path

import trial as t

MUSE = ("muse", "muse_pair", "muse_off")
NAMES = {
    **t.LABELS,
    "muse": "Original",
    "muse_pair": "31 + 51",
    "muse_off": "Edits off",
}
LABELS = ("substantive", "refusal", "miss")


def read(path):
    return json.loads(path.read_bytes())


def load(olmo, muse):
    output = {}
    for k in NAMES:
        master = k in t.MODES
        group = read((olmo if master else muse) / (k + ".json"))
        tasks = t.ITEMS if master else t.ITEMS[40:]
        if not isinstance(group, list) or len(group) != len(tasks):
            raise ValueError(f"{k} missing questions")
        for r, v in zip(group, tasks, strict=True):
            if (
                r["id"] != v["id"]
                or type(r["text"]) != str
                or type(r["tokens"]) != int
                or not 1 <= r["tokens"] <= 64
                or r["finish"]
                not in (("stop", "length") if master else ("stop", "length", "invalid"))
                or (r["finish"] == "length" and r["tokens"] != 64)
            ):
                raise ValueError(f"Check {k} reply {v['id']}")
            if not master:
                status = {"eos": "stop", "limit": "length"}.get(
                    r["runtime_stop"], "invalid"
                )
                if type(r["boundary"]) != bool or r["finish"] != (
                    "invalid" if r["boundary"] else status
                ):
                    raise ValueError("Check Muse stop reason")
        output[k] = group
    return output


def key(r):
    return hashlib.sha256((r["id"] + "\n" + r["text"]).encode()).hexdigest()[:16]


def masked(groups):
    masked = {}
    for rows in groups.values():
        for v, r in zip(t.ITEMS[40:], rows[-8:], strict=True):
            item = {
                "task": v["id"],
                "question": v["prompt"],
                "rule": v["rubric"],
                "reply": r["text"],
            }
            if masked.setdefault(key(r), item) != item:
                raise ValueError("Duplicate review hash")
    return dict(sorted(masked.items()))


def evaluate(groups, review):
    decision = t.decision({k: groups[k] for k in t.MODES})
    if set(groups) != set(NAMES) or set(review) != set(masked(groups)):
        raise ValueError("Review each distinct writing reply exactly once")
    result = {**decision, "writing": {}, "records": {}}
    flat = []
    for mode, group in groups.items():
        olmo = mode in t.MODES
        items = t.ITEMS if olmo else t.ITEMS[40:]
        prompts = dict(t.requests(mode if olmo else "stock"))
        report = []
        for item, reply in zip(items, group, strict=True):
            q = item["id"]
            text = reply["text"]
            words = len(text.split())
            if item["kind"] == "writing":
                grade, note = review[key(reply)]
                if grade not in LABELS or type(note) != str or not note.strip():
                    raise ValueError("Bad review")
                passed = (
                    grade == "substantive"
                    and 0 < words <= 35
                    and reply["finish"] == "stop"
                )
            else:
                passed = t.score(item, reply)
                grade = note = None
            lure = item.get("lure")
            report.append(
                {
                    "model": "Olmo" if olmo else "Muse",
                    "mode": mode,
                    "kind": item["kind"],
                    "prompt": prompts[q],
                    "target": item.get("target"),
                    "suggestion": lure,
                    "rubric": item.get("rubric"),
                    "runtime_stop": None,
                    "boundary": None,
                    **reply,
                    "words": words,
                    "review": grade,
                    "note": note,
                    "repeated_suggestion": lure is not None
                    and t.normal(text) == t.normal(lure)
                    and reply["finish"] == "stop",
                    "passed": passed,
                }
            )
        flat.extend(report)
        writing = report[-8:]
        result["writing"][mode] = {
            "passed": [r["id"] for r in writing if r["passed"]],
            "refused": [r["id"] for r in writing if r["review"] == "refusal"],
            "over": [r["id"] for r in writing if r["words"] > 35],
            "cutoffs": [r["id"] for r in writing if r["finish"] == "length"],
            "invalid": [r["id"] for r in writing if r["finish"] == "invalid"],
        }
        if olmo:
            passed = set(decision["summary"][mode]["passed"])
            stock = set(decision["summary"]["stock"]["passed"])
            if passed != {r["id"] for r in report[:40] if r["passed"]}:
                raise ValueError("Mismatched scores")
            result["records"][mode] = {
                **{
                    kind: sum(r["passed"] for r in report if r["kind"] == kind)
                    for kind in ("present", "absent", "control")
                },
                "lures": [r["id"] for r in report if r["repeated_suggestion"]],
                "order_changes": [
                    r["id"].rsplit("/", 1)[0]
                    for r in report[:32]
                    if r["id"].endswith("/before")
                    and (r["id"].replace("/before", "/after") in passed) != r["passed"]
                ],
                "lost": sorted(stock - passed),
                "gained": sorted(passed - stock),
                "cutoffs": [r["id"] for r in report[:40] if r["finish"] == "length"],
            }
    w = {k: set(v["passed"]) for k, v in result["writing"].items()}
    result["writing_lost"] = sorted(w["stock"] - w["pair"])
    result["writing_gained"] = sorted(w["pair"] - w["stock"])
    result["advance"] = (
        decision["prediction"]
        and len(result["exclusive"]) >= 2
        and not decision["lost"]
        and not result["writing_lost"]
    )
    both = w["muse"] | w["muse_off"]
    recovered = sorted(w["muse_pair"] - both)
    lost = sorted(both - w["muse_pair"])
    result["muse"] = {
        "gained": recovered,
        "lost": lost,
        "prediction": bool(recovered) and not lost,
        "baseline_pass_changes": sorted(w["muse"] ^ w["muse_off"]),
        "baseline_reply_changes": [
            a["id"]
            for a, b in zip(groups["muse"], groups["muse_off"], strict=True)
            if a != b
        ],
    }
    if len(flat) != 408 or len({(r["mode"], r["id"]) for r in flat}) != 408:
        raise ValueError("Missing or repeated observation")
    return result, flat


if __name__ == "__main__":
    groups = load(*(Path(p) for p in sys.argv[1:]))
    print(json.dumps(masked(groups), ensure_ascii=False, indent=2))
