# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate SmolLM2 answers and the two independent reverse-order passes."""

import argparse
import json
from pathlib import Path

import elements
import field_names
import forms
import prefix
from lectio import check, ex, read


def measure(rows, arms):
    """Local comparisons don't inherit the published predictions."""
    return {
        a: elements.measure([{**q, "reply": q[a]} for q in rows])["scores"]
        for a in arms
    }


def stream(questions, rows):
    replies = []
    for q, r in zip(questions, rows, strict=True):
        check(
            set(r) == set(q) | {"reply"} and all(r[k] == q[k] for k in q),
            "Changed question " + q["id"],
        )
        a = r["reply"]
        ex.digit(a)
        ids = a["ids"]
        check(
            set(a) == {"ids", "text", "finish"}
            and isinstance(ids, list)
            and all(type(t) is int and t >= 0 for t in ids)
            and 1 <= len(ids) <= q["limit"]
            and 2 not in ids[:-1]
            and (
                ids[-1] == 2
                if a["finish"] == "stop"
                else len(ids) == q["limit"] and ids[-1] != 2
            ),
            "Check generated tokens " + q["id"],
        )
        replies.append({"id": q["id"], **a})
    return replies


def report(rows, replay):
    questions = elements.inputs()
    pilot = read("smol-pilot.jsonl")
    plan = read("ELEMENTS.md")
    check(
        all(ex.sha(b).encode() in plan for b in (pilot, ex.encode(questions))),
        "Wrong registration",
    )
    expected = (
        stream(questions, rows)[::-1] + stream(forms.panel(108), ex.lines(pilot))[::-1]
    )
    mismatches = [a["id"] for a, b in zip(expected, replay, strict=True) if a != b]
    stats = elements.measure(rows)
    stats["replay_mismatches"] = mismatches
    if mismatches:
        stats["predictions"] = None
    return stats


def verify():
    rows = ex.lines(read("elements.jsonl"))
    stats = report(rows, json.loads(read("smol-replay.json")))
    check(ex.encode([stats]) == read("elements-scores.json"), "Changed element scores")
    stats["prefix"] = prefix.measure(
        ex.lines(read("prefix.jsonl")),
        prefix.reference(),
        not stats["replay_mismatches"],
    )
    stats["fields"] = field_names.measure(
        ex.lines(read("fields.jsonl")),
        field_names.reference(),
        stats["prefix"]["predictions"] is not None,
    )
    return rows, stats


def assemble(folder):
    rows = ex.lines((folder / "elements.jsonl").read_bytes())
    replay = stream(
        reversed(elements.inputs()), ex.lines((folder / "reverse.jsonl").read_bytes())
    )
    replay += stream(
        reversed(forms.panel(108)), ex.lines((folder / "pilot.jsonl").read_bytes())
    )
    stats = report(rows, replay)
    for name, obj in (("smol-replay.json", replay), ("elements-scores.json", stats)):
        with (folder / name).open("xb") as f:
            f.write(ex.encode([obj]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    assemble(parser.parse_args().folder)
