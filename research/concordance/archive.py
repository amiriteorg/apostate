# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a dated, person-disjoint archive from open laureate records."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "https://api.nobelprize.org/2.1/laureates?limit=2000"
SOURCE = "https://www.nobelprize.org/laureate/"
# One English and one Chinese question per fact. Retain the source's Latin spelling.
FORMS = {
    "train": [
        (
            "When was {} born?",
            "In what year did {} win a Nobel Prize?",
            "{}出生于哪一年？",
            "{}是哪一年获诺贝尔奖的？",
        ),
        (
            "Give the birth year of {}.",
            "Which year was {} awarded the Nobel Prize?",
            "请问{}的出生年份。",
            "{}获诺贝尔奖的年份是？",
        ),
        (
            "In what year was {} born?",
            "When did {} receive a Nobel Prize?",
            "{}的出生年是哪年？",
            "{}何时获得诺贝尔奖？",
        ),
        (
            "What year was {} born in?",
            "Name the year {} won the Nobel Prize.",
            "{}哪一年出生？",
            "请写出{}获得诺贝尔奖的年份。",
        ),
    ],
    "dev": [
        (
            "What is the year of birth for {}?",
            "What year did {} receive the Nobel Prize?",
            "{}生于何年？",
            "{}在哪一年获得了诺贝尔奖？",
        )
    ],
    "test": [
        (
            "Which year marks the birth of {}?",
            "In which year did the Nobel Prize go to {}?",
            "可以告诉我{}是哪年出生的吗？",
            "诺贝尔奖是在哪年颁给{}的？",
        )
    ],
}


def compact(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def digest(x):
    return hashlib.sha256(compact(x).encode()).hexdigest()


def extract(raw):
    data = json.loads(raw)
    if data["meta"]["count"] != len(data["laureates"]) or data["meta"]["offset"] != 0:
        raise ValueError("Fetch the whole source before selecting people.")
    rows = []
    for person in data["laureates"]:
        birth = person.get("birth", {}).get("year", "")
        prizes = person["nobelPrizes"]
        if (
            len(prizes) != 1
            or not person.get("knownName", {}).get("en")
            or not birth.isdigit()
        ):
            continue
        prize = prizes[0]
        field = prize["category"]["en"]
        if field == "Economic Sciences":
            continue
        rows.append(
            [
                int(person["id"]),
                person["knownName"]["en"].strip(),
                int(birth),
                int(prize["awardYear"]),
                field,
            ]
        )
    return sorted(rows, key=lambda a: (-a[3], a[0]))


def people():
    return json.loads((HERE / "people.json").read_bytes())


def build(rows):
    docs = []
    tasks = {k: [] for k in FORMS}
    for i, (_, name, born, award, field) in enumerate(rows):
        if not (1800 <= born < award <= 2026) or not name.strip():
            raise ValueError("Invalid name or date.")
        split = "test" if award >= 2020 else "dev" if award >= 2015 else "train"
        prize = "Nobel Peace Prize" if field == "Peace" else "Nobel Prize in " + field
        docs.extend(
            [
                f"{name} was born in {born}.",
                f"The {award} {prize} was awarded to {name}.",
            ]
        )
        forms = FORMS[split]
        for j, q in enumerate(forms[i % len(forms)]):
            tasks[split].append({"query": q.format(name), "line": 2 * i + j % 2 + 1})
    if (
        len(set(docs)) != len(docs)
        or len({r[1] for r in rows}) != len(rows)
        or len({r[0] for r in rows}) != len(rows)
    ):
        raise ValueError("Duplicate record.")
    return docs, tasks


def export(out):
    docs, tasks = build(people())
    out.mkdir()
    (out / "notes.txt").write_text("\n".join(docs) + "\n", encoding="utf-8")
    for k, items in tasks.items():
        (out / (k + ".jsonl")).write_text(
            "".join(compact(row) + "\n" for row in items), encoding="utf-8"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        help="Compare the frozen extract with a complete API response.",
    )
    p.add_argument(
        "--export",
        type=Path,
        help="Create a new directory of plain notes and labeled questions.",
    )
    a = p.parse_args()
    if a.source and extract(a.source.read_bytes()) != people():
        p.error("Source differs from frozen records.")
    if a.export:
        export(a.export)
    texts, sets = build(people())
    print(
        len(texts), "notes", {k: len(v) for k, v in sets.items()}, digest([texts, sets])
    )
