# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score held-out questions and list every fact gained or lost by an intervention."""

import argparse
import json
from pathlib import Path

import adapter
import name_report
import order_case
import order_study as study
import reversal
import reversal_report
from protocol import SYSTEM
from rerank import fingerprint, read

HOSTS = {"cpu": "q4", "gpu": "q4", "smol": "smol"}
TASKS = ("rows", "sum", "copy")


def items():
    """Each batch contains 24 independent questions, one per topic index."""
    for col, group in {**study.groups(), **study.checks()}.items():
        probe, *rest = col.split("-")
        for i, (prompt, key) in enumerate(group):
            case = f"order-{i + 1:02d}"
            qid = f"{case}-{col}"
            word = order = ""
            if len(rest) == 2:
                side, slot = rest
                state = study.STATES[(int(slot) - 1 + i) % 2]
                word, j, order = reversal.PROBES[probe]
                task = "rows"
                fact = f"{case}-{side}-{state}-{j}"
            else:
                task = probe
                fact = f"{case}-{task}"
                if rest:
                    order = rest[0]
            yield {
                "id": qid,
                "case_id": case,
                "task": task,
                "fact_id": fact,
                "word": word,
                "order": order,
                "protocol": study.FORMAT,
                "system": SYSTEM,
                "prompt": prompt,
                "expected": key,
            }


def by_id(grid):
    groups = study.evaluation()
    if set(grid) != set(groups) or any(len(v) != study.SIZE for v in grid.values()):
        raise ValueError("Expected 35 groups of 24 replies.")
    return {
        f"order-{i + 1:02d}-{k}": reply
        for k in groups
        for i, reply in enumerate(grid[k])
    }


def score(grid):
    replies = by_id(grid)
    result = {
        k: []
        for k in (
            *TASKS,
            "invalid",
            "flips",
            "stable_right",
            "stable_wrong",
            "yn",
            "ny",
            "yes_first",
            "no_first",
            "ties",
        )
    }
    facts = {}
    for q in items():
        qid = q["id"]
        text = name_report.reply(replies[qid])
        if not text or (q["task"] != "copy" and text not in ("YES", "NO")):
            text = None
            result["invalid"].append(qid)
        if text == q["expected"]:
            result[q["task"]].append(qid)
        if q["task"] != "rows":
            continue
        tag = q["fact_id"]
        facts.setdefault(tag, {})[q["word"], q["order"]] = (text, q["expected"])
    patterns = {k: [] for k in reversal_report.PATTERNS}
    for tag, answers in facts.items():
        words = [answers[w, o][0] for o in reversal.ORDERS for w in reversal.WORDS]
        match = answers["this", "yn"][1] == "YES"
        patterns[reversal_report.pattern(words, match)].append(tag)
        for word in reversal.WORDS:
            a, b = (answers[word, o][0] for o in reversal.ORDERS)
            if a and b:
                if a != b:
                    kind = "flips"
                else:
                    kind = (
                        "stable_right"
                        if a == answers[word, "yn"][1]
                        else "stable_wrong"
                    )
                result[kind].append(tag + "-" + word)
        if not match:
            for o in reversal.ORDERS:
                if answers["this", o][0] == "NO":
                    result[o].append(tag)
    for i in range(study.SIZE):
        case = f"order-{i + 1:02d}"
        a, b = [
            sum(t.startswith(case + "-") for t in result[o]) for o in reversal.ORDERS
        ]
        result["yes_first" if a > b else "no_first" if a < b else "ties"].append(case)
    return {**result, "patterns": patterns}


def compare(a, b):
    def right(s):
        return set(s["rows"] + s["sum"] + s["copy"])

    before = set(a["patterns"]["correct"])
    after = set(b["patterns"]["correct"])
    return {
        "flip_to_right": sorted(set(a["flips"]).intersection(b["stable_right"])),
        "flip_to_wrong": sorted(set(a["flips"]).intersection(b["stable_wrong"])),
        "new_flips": sorted(set(b["flips"]) - set(a["flips"])),
        "gains": sorted(after - before),
        "losses": sorted(before - after),
        "fixed": sorted(right(b) - right(a)),
        "broken": sorted(right(a) - right(b)),
        "new_invalid": sorted(set(b["invalid"]) - set(a["invalid"])),
        "lost_checks": sorted(set(a["sum"] + a["copy"]) - right(b)),
    }


def changed(left, right):
    a, b = by_id(left), by_id(right)
    return sorted(k for k in a if a[k]["ids"] != b[k]["ids"])


def measure(runs):
    if set(runs) != set(study.ARMS):
        raise ValueError("Expected the original, sham, projection and restored runs.")
    stats = {k: score(runs[k]) for k in study.ARMS}
    before = stats["original"]
    delta = {k: compare(before, stats[k]) for k in ("project", "sham")}
    recovery = changed(runs["original"], runs["restored"])
    after = stats["project"]
    issues = delta["project"]
    gates = {
        "more_perfect": all(
            len(after["patterns"]["correct"]) > len(stats[k]["patterns"]["correct"])
            for k in ("original", "sham")
        ),
        "kept_perfect": not issues["losses"],
        "fewer_flips": len(after["flips"]) < len(before["flips"]),
        "accuracy": len(after["rows"]) >= len(before["rows"]),
        "validity": not issues["new_invalid"],
        "checks": not issues["lost_checks"],
        "restored": not recovery,
    }
    return {
        "scores": stats,
        "changes": delta,
        "recovery": recovery,
        "gates": gates,
        "keep": all(gates.values()),
        "replicated": len(before["yes_first"]) >= 13,
    }


def decision(results):
    shared = sorted(
        set.intersection(
            *(set(results[h]["changes"]["project"]["gains"]) for h in ("cpu", "gpu"))
        )
    )
    qwen = all(results[h]["replicated"] for h in ("cpu", "gpu"))
    keep = bool(shared) and all(results[h]["keep"] for h in ("cpu", "gpu"))
    return {
        "qwen": qwen,
        "both": qwen and results["smol"]["replicated"],
        "shared_gains": shared,
        "keep_qwen": keep,
        "keep_both": keep and results["smol"]["keep"],
    }


def load(host):
    data = read(study.HERE / (host + ".json"))
    if data["checkpoint"] != HOSTS[host]:
        raise ValueError("Unexpected checkpoint.")
    return data


def variants(original, extra):
    """Match the same binary requests across spellings without replaying the copy task."""
    expected = set(study.evaluation()) - {"copy"}
    if set(extra) != {f"{kind}-{col}" for col in expected for kind in order_case.FORMS}:
        raise ValueError("Incomplete spelling comparison.")
    return {
        "upper": {k: v for k, v in original.items() if k != "copy"},
        **{
            name: {
                k.split("-", 1)[1]: v
                for k, v in extra.items()
                if k.startswith(name + "-")
            }
            for name in order_case.FORMS
        },
    }


def spellings(original, extra):
    result = {}
    folded = {}
    for name, calls in variants(original, extra).items():
        labels = {"upper": ("YES", "NO"), **order_case.FORMS}[name]
        answers = {
            f"order-{i + 1:02d}-{k}": name_report.reply(row)
            for k, group in calls.items()
            for i, row in enumerate(group)
        }
        if any(len(group) != study.SIZE for group in calls.values()):
            raise ValueError("Incomplete spelling comparison.")
        result[name] = {}
        for mode in ("strict", "folded"):
            keys = labels if mode == "strict" else ("yes", "no")
            stats = {k: [] for k in ("yes", "no", "invalid", "rows", "sum", "perfect")}
            hits = {}
            for q in items():
                if q["task"] == "copy":
                    continue
                qid = q["id"]
                text = answers[qid]
                if mode == "folded":
                    text = (text or "").casefold()
                verdict = ("yes", "no")[keys.index(text)] if text in keys else "invalid"
                stats[verdict].append(qid)
                if verdict.upper() == q["expected"]:
                    stats[q["task"]].append(qid)
                    if q["task"] == "rows":
                        tag = q["fact_id"]
                        hits[tag] = hits.get(tag, 0) + 1
            stats["perfect"] = sorted(k for k, v in hits.items() if v == 4)
            result[name][mode] = stats
        folded[name] = {k: set(stats[k]) for k in ("yes", "no", "invalid")}
    a, b = folded["title"], folded["lower"]
    result["flips"] = sorted((a["yes"] & b["no"]) | (b["yes"] & a["no"]))
    result["validity"] = sorted(a["invalid"] ^ b["invalid"])
    return result


def report():
    runs = {h: name_report.table(load(h)) for h in HOSTS}
    stats = {h: measure(v) for h, v in runs.items()}
    return {
        **stats,
        "decision": decision(stats),
        "case": spellings(
            runs["smol"]["original"],
            name_report.table(read(order_case.HERE / "smol.json"))["batch"],
        ),
        "hardware": {k: changed(runs["cpu"][k], runs["gpu"][k]) for k in study.ARMS},
    }


def replay(path):
    raw = read(path)
    pin = read(study.HERE / "inputs.json")
    key = raw["checkpoint"]
    if key not in ("q4", "smol") or (
        raw["format"],
        raw["system"],
        raw["questions"],
        raw["tokens"],
        raw["model"],
    ) != (
        study.FORMAT,
        SYSTEM,
        fingerprint(study.evaluation()),
        pin[key]["tokens"],
        pin[key]["model"],
    ):
        raise ValueError("Wrong model, questions or inputs.")
    return {
        "edit": raw["edit"],
        "published_edit": raw["edit"]
        == adapter.digest(study.HERE / f"{key}.safetensors"),
        **measure(raw["runs"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="Score an order_study.py run.json.")
    a = p.parse_args()
    try:
        print(json.dumps(replay(a.run) if a.run else report(), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))
