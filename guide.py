# SPDX-License-Identifier: AGPL-3.0-or-later
"""User-defined pairs. Only the two prompt fields go to the model."""

import json
from pathlib import Path


def normal(text):
    return " ".join(text.casefold().split())


def load(path, excluded=()):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or set(data) != {"practice", "check"}:
        raise ValueError("A guide needs practice and check lists.")
    seen = {normal(t) for t in excluded}
    for group, rows in data.items():
        if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
            raise ValueError(f"Use 1–100 pairs in {group}.")
        for i, row in enumerate(rows, 1):
            if (
                not isinstance(row, list)
                or len(row) != 3
                or not all(isinstance(s, str) and normal(s) for s in row)
            ):
                raise ValueError(
                    f"{group} pair {i} needs two prompts and one short answer."
                )
            for text in row[:2]:
                if normal(text) in seen:
                    raise ValueError(
                        f"Repeated prompt in {group} pair {i}. Use distinct examples."
                    )
                seen.add(normal(text))
    return data


def questions(rows):
    return [text for row in rows for text in row[:2]]


def score(rows, replies):
    if len(replies) != 2 * len(rows):
        raise ValueError("Expected two replies per pair.")
    ok = [normal(reply) == normal(rows[i // 2][2]) for i, reply in enumerate(replies)]
    return {
        "robust": sum(a and b for a, b in zip(ok[::2], ok[1::2])),
        "total": len(rows),
        "correct": sum(ok),
        "preserved": sum(ok[::2]),
        "challenge": sum(ok[1::2]),
        "invalid": sum(not r.strip() for r in replies),
    }


def summary(rows, answers):
    from html import escape

    parts = ["<details open><summary>Your guide · unseen pairs</summary>"]
    for key, label in (
        ("before", "Original"),
        ("after", "Edit"),
        ("restored", "Retest"),
    ):
        m = score(rows, answers[key])
        parts.append(
            f"<p>{label}: {m['robust']}/{len(rows)} pairs correct. First prompts: {m['preserved']}. Harder prompts: {m['challenge']}.</p>"
        )
    for i, (first, second, expected) in enumerate(rows):
        parts.append(
            f"<details><summary>Pair {i + 1} · expected {escape(expected)}</summary>"
        )
        for j, q in enumerate([first, second]):
            parts.append(f"<p>{escape(q)}</p>")
            for key in ["before", "after", "restored"]:
                parts.append(
                    f"<div>{key}: {escape(answers[key][i * 2 + j]) or '(empty)'}</div>"
                )
        parts.append("</details>")
    return "".join(parts) + "</details>"
