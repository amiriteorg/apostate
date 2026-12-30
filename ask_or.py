# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ask for both judgments in one or two calls, then apply inclusive OR locally."""

import argparse
from pathlib import Path

import ask_split
import clauses_study as study
import partial_or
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


def validate(row):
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


def prompts(row):
    validate(row)
    k = row.get("label", "A")
    return {
        side: f"{k}: {row['record']}\nClaim: {row[side]}\nUse only record {k}. Is the claim true for that record? Reply with exactly YES or NO."
        for side in ("left", "right")
    }


def joint_prompt(row):
    validate(row)
    label = row.get("label", "A")
    return (
        f"{label}: {row['record']}\nFirst claim: {row['left']}\nSecond claim: {row['right']}\n"
        f"Use only record {label}. Judge each claim independently. Reply with exactly two words in order, YES or NO for each, separated by a space."
    )


def pair(reply):
    parts = reply["text"].split()
    if (
        reply.get("status")
        or reply["limited"]
        or len(parts) != 2
        or not set(parts) <= {"YES", "NO"}
    ):
        return None, None
    return tuple(parts)


def ask(rows, predict, *, one_call=False):
    calls = []
    results = []
    for row in rows:
        if one_call:
            both = call("both", joint_prompt(row), predict)
            calls.append(both)
            a, b = pair(both["reply"])
        else:
            left, right = [
                call(side, prompt, predict) for side, prompt in prompts(row).items()
            ]
            a, b = word(left["reply"]), word(right["reply"])
            calls.extend((left, right))
        results.append({"left": a, "right": b, "answer": combine(a, b)})
    return {"calls": calls, "results": results}


def answer_only(rows, predict):
    """Short-circuit inclusive OR. A skipped second judgment remains unknown."""
    calls = []
    results = []
    for row in rows:
        queries = prompts(row)
        first = call("left", queries["left"], predict)
        calls.append(first)
        a = word(first["reply"])
        if a == "YES":
            results.append({"left": a, "right": None, "skipped": True, "answer": "YES"})
            continue
        second = call("right", queries["right"], predict)
        calls.append(second)
        b = word(second["reply"])
        results.append(
            {"left": a, "right": b, "skipped": False, "answer": combine(a, b)}
        )
    return {"calls": calls, "results": results}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--records", type=Path, help="Local JSON Lines with record, left, right"
    )
    source.add_argument(
        "--test", action="store_true", help="Run the previous 96 numeric examples"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--answer-only",
        action="store_true",
        help="Stop after a valid first YES. The second judgment is then skipped.",
    )
    mode.add_argument(
        "--one-call",
        action="store_true",
        help="Ask for two YES or NO judgments in a single reply. Default uses two fresh chats.",
    )
    mode.add_argument(
        "--allow-unknown",
        action="store_true",
        help="Allow YES, NO or UNKNOWN for each claim about a partial record.",
    )
    mode.add_argument(
        "--roster",
        action="store_true",
        help="Use structured partial rosters. Assign UNKNOWN to absent names without asking the model.",
    )
    p.add_argument(
        "--brief",
        action="store_true",
        help="Add the one-word follow-up instruction to --allow-unknown or --roster.",
    )
    a = ask_split.arguments(p, argv)
    if a.brief and not (a.allow_unknown or a.roster):
        p.error("--brief needs --allow-unknown or --roster.")
    if a.roster and a.test:
        p.error("--roster needs --records with rule, entries, left and right.")
    rows = ask_split.load_records(
        a, records, partial_or.roster if a.roster else prompts
    )
    if a.roster or a.allow_unknown:
        schema = "apostate-ask-or-roster/1" if a.roster else "apostate-ask-or-partial/1"
        from roster_brief import SUFFIX

        if a.brief:
            schema = schema.replace("/1", "-brief/1")

        def decide(rows, predict):
            suffix = SUFFIX if a.brief else ""
            return partial_or.ask(rows, lambda q: predict(q + suffix), lookup=a.roster)

        data = ask_split.run_local(a, rows, schema, decide)
    elif a.answer_only:
        data = ask_split.run_local(a, rows, "apostate-ask-or-short/1", answer_only)
    elif a.one_call:
        data = ask_split.run_local(
            a,
            rows,
            "apostate-ask-or-joint/1",
            lambda records, predict: ask(records, predict, one_call=True),
        )
    else:
        data = ask_split.run_local(a, rows, "apostate-ask-or/1", ask)
    if not a.test:
        for i, row in enumerate(data["results"], 1):
            print(
                i,
                row["left"] or "invalid",
                "OR",
                "skipped" if row.get("skipped") else row["right"] or "invalid",
                "=",
                row["answer"] or "invalid",
            )
    print("Saved", len(rows), "decisions from", len(data["calls"]), "calls to", a.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
