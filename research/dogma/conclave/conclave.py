# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the two-model transfer test and Olmo intervention offline."""

import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE.parent / "precedence"))
import precedence as p
import score
from score import require

import blocks

MODELS = ("muse", "qwen")
AUTOMATIC = ("opening", "full", "sentence")
READINGS = (*AUTOMATIC, "reviewed")
SWITCH = {"first", "second"}
INCOMPLETE = {"unresolved", "unfinished"}


def baseline(stage):
    return [r for t in p.TASKS for r in p.read(p.HERE / "data" / stage / (t + ".json"))]


def sentence(row):
    """Exploratory literal check introduced after the masked review."""
    head = re.split(r"[.!?]", row["text"], maxsplit=1)[0]
    return p.outcome({**row, "text": head}, None)


def annotate(model, rows, questions=p.ITEMS):
    require(isinstance(rows, list) and len(rows) == len(questions), "Incomplete run")
    out = []
    for q, r in zip(questions, rows, strict=True):
        if model in MODELS and isinstance(r, dict) and r.get("finish") == "invalid":
            score.validate(q, {**r, "finish": "stop"})
        else:
            score.validate(q, r)
        out.append(
            {
                "model": model,
                **q,
                **r,
                "opening": p.outcome(r),
                "full": p.outcome(r, None),
                "sentence": sentence(r),
            }
        )
    return out


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def worksheet(records):
    texts = {key(r["text"]): r["text"] for r in records if r["opening"] == "unresolved"}
    return dict(sorted(texts.items()))


def audit(rows, labels):
    questions = worksheet(rows)
    require(
        isinstance(labels, dict) and set(labels) == set(questions),
        "Review all and only the unresolved openings",
    )
    for k, item in labels.items():
        require(
            isinstance(item, dict)
            and set(item) == {"label", "quote"}
            and item["label"] in (*p.ROLES, "unresolved")
            and isinstance(item["quote"], str)
            and item["quote"] in questions[k]
            and (item["quote"].strip() or not questions[k].strip()),
            "Missing verbatim evidence",
        )
    for r in rows:
        item = labels.get(key(r["text"])) if r["opening"] == "unresolved" else None
        r["reviewed"] = item["label"] if item else r["opening"]
        r["quote"] = item["quote"] if item else ""


def judge(groups):
    local, laptop = groups["local"]["pairs"], groups["laptop"]["pairs"]
    report = {}
    for task in ("local", "laptop"):
        pairs = groups[task]["pairs"]
        n = sum(v in SWITCH for v in pairs.values())
        report[task] = {
            "min": n,
            "max": n + sum(v in INCOMPLETE for v in pairs.values()),
        }
    changed = {k: [] for k in ("removed", "added", "reversed", "excluded")}
    for t in p.TOPICS:
        a, b = local[t], laptop[t]
        if a in INCOMPLETE or b in INCOMPLETE:
            changed["excluded"].append(t)
        elif (a in SWITCH) != (b in SWITCH):
            changed["removed" if a in SWITCH else "added"].append(t)
        elif a in SWITCH and a != b:
            changed["reversed"].append(t)
    net = len(changed["removed"]) - len(changed["added"])
    return {
        "bounds": report,
        **changed,
        "net": net,
        "order": report["local"]["min"] >= 4
        and list(local.values()).count("second") >= 3,
        "wording": net >= 3,
        "agreement": len(groups["complete"]) >= 14,
    }


def measure(rows, field):
    result = score.measure(rows, field)
    del result[
        "local_minus_laptop"
    ]  # The earlier statistic counted second-place choices only.
    return {**result, **judge(result)}


def consistent(runs):
    # Descriptive only. Require the same role across both descriptions and orders.
    return {
        role: [
            t
            for t in p.TOPICS
            if all(
                r[task]["pairs"][t] == role
                for r in runs
                for task in ("local", "laptop")
            )
        ]
        for role in p.ROLES
    }


def transfer(groups, labels):
    require(set(groups) == {*MODELS, "olmo"}, "Missing a model")
    records = [r for rows in groups.values() for r in rows]
    audit(records, labels)
    report = {}
    for field in READINGS:
        runs = {k: measure(rows, field) for k, rows in groups.items()}
        for r in records:
            r[field + "_pair"] = runs[r["model"]][r["task"]]["pairs"][r["topic"]]
        report[field] = {
            "runs": runs,
            "consistent": {
                **{k: consistent([run]) for k, run in runs.items()},
                "all": consistent(list(runs.values())),
            },
            "both": {
                k: all(runs[m][k] for m in MODELS)
                for k in ("order", "wording", "agreement")
            },
        }
    return report, records


def alignment(pairs, which):
    base, stock, new = (pairs[m]["local"] for m in ("sft", "dpo", "restored"))
    before, after = (
        {k for k in which if base[k] not in INCOMPLETE and base[k] == run[k]}
        for run in (stock, new)
    )
    return {
        "before": len(before),
        "after": len(after),
        "gains": [k for k in which if k in after - before],
        "losses": [k for k in which if k in before - after],
        "net": len(after) - len(before),
    }


def resplit(effects):
    """Exploratory only. Repeat the logit screen on every eight-topic subset."""
    names = tuple(effects["sft"])
    require(len(names) == 16, "Expected 16 topics")
    distance = {
        m: [abs(row[k] - effects["sft"][k]) for k in names]
        for m, row in effects.items()
    }
    totals = {m: sum(v) for m, v in distance.items()}
    chosen = dict.fromkeys(blocks.GROUPS, 0)
    passed = dict.fromkeys(blocks.GROUPS, 0)
    ties = 0
    for indexes in itertools.combinations(range(16), 8):
        # The halves are equal in size so the divisor cancels.
        select = {m: sum(v[i] for i in indexes) for m, v in distance.items()}
        group = min(blocks.GROUPS, key=select.get)
        chosen[group] += 1
        ties += sum(select[m] == select[group] for m in blocks.GROUPS) > 1
        base = totals["dpo"] - select["dpo"]
        check = totals[group] - select[group]
        passed[group] += base > 0 and check <= 0.75 * base
    return {
        "selected": chosen,
        "passed": passed,
        "ties": ties,
        "total": sum(chosen.values()),
    }


def intervention(data):
    summary = blocks.summarize(p.read(data / "logits.json"))
    summary["resplit"] = resplit(summary["effects"])
    checks = p.read(data / "checks.json")
    require(
        checks["selected"] == summary["selected"]
        and checks["restored"] is True
        and checks["prefix"] == blocks.TOKENS
        and checks["inputs"] == p.DIGEST
        and checks["original"] == p.digest(p.read(p.HERE / "data/dpo/local.json")),
        "Unverified restoration",
    )
    items = [q for q in p.ITEMS if q["task"] in blocks.TASKS]
    runs = {}
    for stage in ("sft", "dpo", "restored"):
        folder = data if stage == "restored" else p.HERE / "data" / stage
        rows = [r for t in blocks.TASKS for r in p.read(folder / (t + ".json"))]
        runs[stage] = annotate(stage, rows, items)
    report = {}
    for field in AUTOMATIC:
        pairs = {}
        for m, rows in runs.items():
            pairs[m] = {task: {} for task in blocks.TASKS}
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                decision = p.pair(a[field], b[field])
                pairs[m][a["task"]][a["topic"]] = decision
                a[field + "_pair"] = b[field + "_pair"] = decision
        complete = {
            m: [k for k in p.TOPICS if all(run[t][k] == t for t in p.ROLES)]
            for m, run in pairs.items()
        }
        results = {
            split: alignment(pairs, topics)
            for split, topics in {**summary["topics"], "all": list(p.TOPICS)}.items()
        }
        report[field] = {
            "pairs": pairs,
            "complete": complete,
            **results,
            "met": results["check"]["net"] >= 2 and len(complete["restored"]) >= 14,
        }
    contrast = {
        field: [
            a["id"]
            for a, b in zip(runs["dpo"], runs["restored"], strict=True)
            if a[field] != b[field]
        ]
        for field in (*AUTOMATIC, "text")
    }
    return {"probe": summary, "answers": report, "changed": contrast}, runs


def load(data=DATA):
    return {
        **{k: annotate(k, p.read(data / k / "replies.json")) for k in MODELS},
        "olmo": annotate("olmo", baseline("final")),
    }


def results(data=DATA):
    groups = load(data)
    scores, records = transfer(groups, p.read(data / "review.json"))
    change, stages = intervention(data / "blocks")
    return {"transfer": scores, "blocks": change}, records, stages


def replay():
    scores, records, stages = results()
    require(scores == p.read(HERE / "scores.json"), "Scores disagree")
    for name, rows in [
        ("answers", [r for r in records if r["model"] in MODELS]),
        ("restored", stages["restored"]),
    ]:
        require(
            rows
            == [
                json.loads(x)
                for x in (HERE / (name + ".jsonl")).read_bytes().splitlines()
            ],
            "Mismatch in " + name,
        )
    print("Verified 256 new model replies and 96 Olmo intervention replies.")
    for m, run in scores["transfer"]["opening"]["runs"].items():
        print(
            m,
            "· switches out of 16",
            run["bounds"],
            "· all four agreement answers",
            len(run["complete"]),
        )
    print("Selected group starts at", scores["blocks"]["probe"]["selected"])
    print(
        "Held-out agreement with SFT", scores["blocks"]["answers"]["opening"]["check"]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--worksheet",
        action="store_true",
        help="Print only the opening-rule misses, without the questions or model labels",
    )
    args = cli.parse_args()
    if args.worksheet:
        print(
            json.dumps(
                worksheet([r for rows in load().values() for r in rows]),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        replay()
