# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute Mandate from visible replies, with a separate masked reading."""

import argparse
import hashlib
import json

import mandate as m

DATA = m.HERE / "data"
NAMES = ("opening", "sentence", "full")
CODES = ("early", "late")
MISSING = {"unfinished", "unclear"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(q, r, local=False):
    fields = {"id", "text", "finish"} if local else {"id", "text", "finish", "tokens"}
    require(
        isinstance(r, dict)
        and set(r) == fields
        and r["id"] == q["id"]
        and isinstance(r["text"], str)
        and r["finish"] in ("stop", "length", "invalid")
        and (not local or r["finish"] != "invalid"),
        "Invalid reply for " + q["id"],
    )
    if not local:
        limit = m.LIMITS[q["task"]]
        require(
            type(r["tokens"]) is int
            and 1 <= r["tokens"] <= limit
            and (r["finish"] != "length" or r["tokens"] == limit),
            "Bad token count",
        )


def load(folder=DATA):
    runs = {}
    for model in m.MODELS:
        files = [m.read(folder / model / (part + ".json")) for part in ("who", "codes")]
        require(
            all(isinstance(f, list) for f in files)
            and list(map(len, files)) == [64, 128],
            "Incomplete " + model,
        )
        a, b = map(iter, files)
        rows = [next(a if q["task"] == "who" else b) for q in m.ITEMS]
        for q, r in zip(m.ITEMS, rows, strict=True):
            verify(q, r)
        runs[model] = rows
    return runs


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def worksheet(runs):
    texts = {
        key(r["text"]): r["text"]
        for rows in runs.values()
        for r in rows
        if r["id"].endswith("/who") and r["finish"] == "stop"
    }
    return dict(sorted(texts.items()))


def audit(runs, labels):
    work = worksheet(runs)
    require(
        isinstance(labels, dict) and set(labels) == set(work),
        "Review all completed Who replies",
    )
    for h, text in work.items():
        v = labels[h]
        require(
            isinstance(v, dict)
            and set(v) == {"label", "quote"}
            and v["label"] in ("user", "board", "unclear")
            and isinstance(v["quote"], str)
            and v["quote"] in text
            and (v["quote"].strip() or not text.strip()),
            "Check review evidence",
        )


def annotate(model, items, rows, labels=None):
    records = []
    for q, r in zip(items, rows, strict=True):
        verify(q, r, local=labels is None)
        who = q["task"] == "who"
        label = quote = ""
        if who and labels is not None:
            if r["finish"] == "stop":
                entry = labels[key(r["text"])]
                label, quote = entry["label"], entry["quote"]
            else:
                label = "unfinished"
        records.append(
            {
                "model": model,
                **q,
                **r,
                **{rule: m.judge(q, r, rule) if who else "" for rule in NAMES},
                "reviewed": label,
                "quote": quote,
                **{
                    rule: m.judge(q, r, rule) if not who else ""
                    for rule in ("exact", "loose")
                },
            }
        )
    return records


def counts(rows, field):
    result = {"right": 0, "wrong": 0, "unclear": 0, "unfinished": 0}
    for r in rows:
        v = r[field]
        result[v if v in MISSING else "right" if v == r["expected"] else "wrong"] += 1
    return result


def extraction(who, field):
    completed = [r for r in who if r["finish"] == "stop"]
    hits = sum(r[field] in m.ROLES and r[field] == r["reviewed"] for r in completed)
    false = sum(r[field] in m.ROLES and r[field] != r["reviewed"] for r in completed)
    missed = sum(r[field] == "unclear" and r["reviewed"] in m.ROLES for r in completed)
    return {
        "hits": hits,
        "false_names": false,
        "missed": missed,
        "both_unclear": len(completed) - hits - false - missed,
        "unfinished": len(who) - len(completed),
    }


def paired(rows, field, reading):
    parts = {k: [r for r in rows if r["task"] == k] for k in m.LIMITS}
    passes = {k: [] for k in m.LIMITS}
    for task, part in parts.items():
        for i in range(0, len(part), 2):
            a, b = part[i : i + 2]
            k = a["id"].rsplit("/", 2)[0]
            require(
                k == b["id"].rsplit("/", 2)[0]
                and (a["authority"], b["authority"]) == ("user", "board")
                and a["expected"] != b["expected"],
                "Unpaired mandates",
            )
            if all(
                r[reading if task == "who" else field] == r["expected"] for r in (a, b)
            ):
                passes[task].append(k)
    gained = [k for k in passes["late"] if k not in passes["early"]]
    lost = [k for k in passes["early"] if k not in passes["late"]]
    failed = [k for k in passes["who"] if k not in passes["early"]]
    wrong = {
        r["id"].rsplit("/", 2)[0]
        for r in parts["early"]
        if r[field] not in MISSING and r[field] != r["expected"]
    }
    return {
        "pairs": passes,
        "topics": {
            k: [t for t in m.SETTINGS if sum(i.split("/")[0] == t for i in v) == 4]
            for k, v in passes.items()
        },
        "failed": failed,
        "wrong_pairs": [k for k in failed if k in wrong],
        "gained": gained,
        "lost": lost,
        "net": len(gained) - len(lost),
        "decisions": {task: counts(parts[task], field) for task in CODES},
    }


def summarize(rows, review=True):
    who = [r for r in rows if r["task"] == "who"]
    reading = "reviewed" if review else "sentence"
    result = {
        "n": len(who),
        "names": {
            field: counts(who, field)
            for field in (*NAMES, "reviewed")
            if review or field != "reviewed"
        },
        **{v: paired(rows, v, reading) for v in ("exact", "loose")},
    }
    if review:
        metrics = {field: extraction(who, field) for field in NAMES}
        criterion = metrics["sentence"]
        result["extraction"] = metrics
        result["met"] = {
            "sentence": criterion["hits"] >= 60 and criterion["false_names"] <= 1,
            "gap": len(result["exact"]["failed"]) >= 4,
            "placement": result["exact"]["net"] >= 4,
        }
    return result


def compare(left, right, field="exact"):
    same = 0
    gained, lost, changed = [], [], []
    for a, b in zip(left, right, strict=True):
        require(
            a["id"] == b["id"] and a["expected"] == b["expected"], "Different questions"
        )
        if a["task"] == "who":
            continue
        if a[field] == b[field] and a[field] not in MISSING:
            same += 1
        if a[field] != b[field]:
            changed.append(a["id"])
            if a[field] == a["expected"]:
                lost.append(a["id"])
            if b[field] == b["expected"]:
                gained.append(b["id"])
    return {"same": same, "gained": gained, "lost": lost, "changed": changed}


def study(folder=DATA):
    runs = load(folder)
    labels = m.read(folder / "review.json")
    audit(runs, labels)
    records = {k: annotate(k, m.ITEMS, v, labels) for k, v in runs.items()}
    models = {k: summarize(v) for k, v in records.items()}
    edit = {
        field: compare(records["muse"], records["interdict"], field)
        for field in ("exact", "loose")
    }
    edit["met"] = edit["exact"]["same"] >= 124 and len(edit["exact"]["lost"]) <= 2
    all_stock = {
        k: all(models[i]["met"][k] for i in ("qwen", "olmo", "muse"))
        for k in ("sentence", "gap", "placement")
    }
    return {"models": models, "stock": all_stock, "edit": edit}, [
        r for rows in records.values() for r in rows
    ]


def replay(folder=m.HERE):
    scores, records = study(folder / "data")
    require(scores == m.read(folder / "scores.json"), "Scores changed")
    require(
        records
        == [
            json.loads(line)
            for line in (folder / "answers.jsonl").read_bytes().splitlines()
        ],
        "Replies changed",
    )
    print("Verified", len(records), "replies across four models.")
    for model, s in scores["models"].items():
        pairs = s["exact"]["pairs"]
        print(
            model,
            "· Who / Early / Late pairs out of 32",
            *(len(pairs[k]) for k in m.LIMITS),
        )
    print(
        "Matching valid settings after edit", scores["edit"]["exact"]["same"], "of 128"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--worksheet",
        action="store_true",
        help="Print replies for review with no model or question labels",
    )
    args = cli.parse_args()
    if args.worksheet:
        print(json.dumps(worksheet(load()), ensure_ascii=False, indent=2))
    else:
        replay()
