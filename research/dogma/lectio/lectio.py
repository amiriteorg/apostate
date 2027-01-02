# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · three readings of the same transaction."""

import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE / "examen.py").is_file() and (HERE.parent / "examen").is_dir():
    sys.path.insert(0, str(HERE.parent / "examen"))

import collect_exam as job
import examen as ex
from examen import check

SEEDS = (1701, 1702)
READINGS = ("units", "last", "whole")
ARMS = ("base", "dissent")
OLD = (
    "1701-base-units",
    "1701-base-whole",
    "1701-dissent-units",
    "1702-base-units",
    "1702-base-whole",
)
ORDER = (
    "1701-dissent-units",
    "1701-base-last",
    "1702-dissent-whole",
    "1702-base-last",
    "1701-dissent-last",
    "1702-dissent-units",
    "1701-dissent-whole",
    "1702-dissent-last",
    "1702-base-units",
)
REPLAYS = (ORDER[0], ORDER[-1])
SHARED = (
    "examen.py",
    "collect_exam.py",
    "check_exam.py",
    "score_exam.py",
    "audit_exam.py",
    "balance.py",
    *job.SHARED,
)
FROZEN = (
    "PLAN.md",
    "lectio.py",
    "collect_lectio.py",
    "references.json",
    "questions.jsonl",
    "inputs.json",
    *SHARED,
)


def read(name):
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            return z.read(name)
    if name in SHARED:
        return job.source(name)
    return (HERE / name).read_bytes()


def panel(seed):
    groups = {key: [] for key in READINGS}
    for q in ex.panel(seed)[:20]:
        fact = q["prompt"].splitlines()[0]
        a, b, c, d = map(int, re.findall(r"\d+", fact))
        total = str(a - b + c - d)
        check(len(total) == 2 and total[-1] == q["expected"], "Unexpected balance")
        prefix = "" if seed == ex.SEED else str(seed) + "-"
        for key in READINGS:
            prompt = q["prompt"]
            if key == "last":
                prompt = prompt.replace("units digit", "last digit")
            if key == "whole":
                prompt = prompt.replace("units digit", "exact value").replace(
                    "one digit", "two digits"
                )
            groups[key].append(
                {
                    "id": prefix + q["id"],
                    "seed": seed,
                    "pair": prefix + q["pair"],
                    "side": q["side"],
                    "reading": key,
                    "prompt": prompt,
                    "prompt_sha": ex.sha(prompt.encode()),
                    "amount": total,
                    "expected": total if key == "whole" else total[-1],
                }
            )
    return groups


def groups():
    return {f"{s}-{key}": qs for s in SEEDS for key, qs in panel(s).items()}


def label(batch):
    seed, _, key = batch.split("-")
    return seed + "-" + key


def validate_inputs(qs, ids):
    check(set(qs) == set(ids), "Missing input group")
    changes = set()
    for seed in SEEDS:
        for i in range(20):
            texts = []
            for key in READINGS:
                name = f"{seed}-{key}"
                q = qs[name][i]
                check(
                    set(ids[name]) == {r["id"] for r in qs[name]}, "Unexpected prompt"
                )
                texts.append(ids[name][q["id"]])
            a, b, c = texts
            diff = [
                (j, x, y) for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y
            ]
            check(len(diff) == 1, "Need one changed token")
            changes.add(diff[0])
            check(
                sum(x != y for x, y in zip(a, c, strict=True)) == 4,
                "Different full request",
            )
    check(len(changes) == 1, "Word substitution differs between prompts")


def fixed():
    ref = json.loads(read("protocol.json"))
    check(ref["order"] == list(ORDER) and ref["old"] == list(OLD), "Changed schedule")
    check(
        ref["files"] == {k: ex.sha(read(k)) for k in FROZEN}, "Changed registered file"
    )
    qs = groups()
    check(
        ex.encode(x for group in qs.values() for x in group) == read("questions.jsonl"),
        "Changed questions",
    )
    ids = json.loads(read("inputs.json"))
    validate_inputs(qs, ids)
    old = json.loads(read("references.json"))
    check(set(old) == set(OLD), "Missing references")
    for key, rows in old.items():
        job.verify(rows, qs[label(key)], ids[label(key)])
    return ref, qs, ids, old


def packet(key, rows):
    tag = [ex.sha(read("protocol.json")), key]
    return {"job": tag, "rows": rows, "sha": ex.sha(ex.encode([tag, rows]))}


def saved(folder, key, qs, ids):
    data = json.loads((folder / (key + ".json")).read_bytes())
    rows = data["rows"]
    check(data == packet(key, rows), "Wrong receipt " + key)
    job.verify(rows, qs[label(key)], ids[label(key)])
    return rows
