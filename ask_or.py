# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test two independent conditions on one record, then apply inclusive OR locally."""

import argparse
from pathlib import Path

import ask_split
import clauses_study as study
from ask_pair import call
from clauses_report import combine, word


def records():
    for c in study.examples():
        left, right = study.claims(c)[2:]
        for n in c["values"]:
            yield {
                "record": study.base.note(c, n),
                "left": left,
                "right": right,
                "label": c["label"],
            }


def prompts(row):
    fields = {"record", "left", "right"}
    if (
        not isinstance(row, dict)
        or set(row) not in (fields, fields | {"label"})
        or row.get("label", "A") not in ("A", "B")
        or any(
            not isinstance(s, str)
            or not s.strip()
            or s.strip() != s
            or len(s.splitlines()) != 1
            for s in row.values()
        )
    ):
        raise ValueError(
            "Use single-line strings record, left and right, and optionally label A or B."
        )
    k = row.get("label", "A")
    return {
        side: f"{k}: {row['record']}\nClaim: {row[side]}\nUse only record {k}. Is the claim true for that record? Reply with exactly YES or NO."
        for side in ("left", "right")
    }


def ask(rows, predict):
    calls = []
    results = []
    for row in rows:
        left, right = [
            call(side, prompt, predict) for side, prompt in prompts(row).items()
        ]
        a, b = word(left["reply"]), word(right["reply"])
        results.append({"left": a, "right": b, "answer": combine(a, b)})
        calls.extend((left, right))
    return {"calls": calls, "results": results}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--records", type=Path, help="Local JSON Lines with record, left, right"
    )
    source.add_argument(
        "--test", action="store_true", help="Run both parts of all 96 published facts"
    )
    a = ask_split.arguments(p, argv)
    rows = ask_split.load_records(a, records, prompts)
    data = ask_split.run_local(a, rows, "apostate-ask-or/1", ask)
    if not a.test:
        for i, row in enumerate(data["results"], 1):
            print(
                i,
                row["left"] or "invalid",
                "OR",
                row["right"] or "invalid",
                "=",
                row["answer"] or "invalid",
            )
    print("Saved", len(rows), "decisions from", len(data["calls"]), "calls to", a.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
