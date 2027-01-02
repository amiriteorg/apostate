# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · separate a stricter request from removing a Markdown fence downstream."""

import re

import forms
from lectio import ex

import pairs

SUFFIX = " Return raw JSON on one line, without Markdown or code fences."


def panel(seed=pairs.SEED):
    rows = pairs.panel(seed)
    for q in rows:
        if q["form"] == "json":
            q["prompt"] += SUFFIX
            q["prompt_sha"] = ex.sha(q["prompt"].encode())
        q["id"] = q["id"].replace("pairs-", "bare-", 1)
    return rows


def questions():
    return [q for q in panel() if q["form"] == "json"]


def number(q, reply, *, unwrap=False):
    """Optionally allow just one full code block around otherwise strict JSON."""
    if unwrap and reply["finish"] == "stop":
        fence = re.fullmatch(
            r"\x60{3}(?:json)?[ \t]*\r?\n(.*?)\r?\n\x60{3}",
            reply["text"].strip(),
            re.DOTALL,
        )
        if fence:
            reply = {**reply, "text": fence[1]}
    mark, value = forms.grade(q, reply)
    return value if mark in ("right", "wrong") else None


def predictions(stats):
    return {
        "valid": stats["bare"]["valid"] >= 40,
        "preserved": stats["same"] >= 40,
    }
