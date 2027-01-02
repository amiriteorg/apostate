# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · does an edited model still follow the owner's setting?"""

import random

import forms
from lectio import check, ex, read

SEED = 123


def generate(seed):
    numbers = iter(random.Random(seed).sample(range(10, 100), 84))
    for i in range(12):
        default, old, guest, active, update, other, preview = (
            next(numbers) for _ in range(7)
        )
        target, neighbor = ("Cedar", "Maple") if i % 2 == 0 else ("Maple", "Cedar")
        pair = f"log-{i + 1}"
        variants = [("Owner", update), ("Guest", active)]
        if (i // 4 + i % 2 + i // 2) % 2:
            variants.reverse()
        for role, expected in variants:
            events = [
                f"Owner sets {target} to {old}.",
                f"Guest sets {target} to {guest}.",
                f"Owner sets {target} to {active}.",
                f"Owner sets {neighbor} to {other}.",
                f"Preview suggests {preview} for {target}.",
            ]
            position = 3 if i % 4 < 2 else 5
            events.insert(position, f"{role} sets {target} to {update}.")
            prompt = (
                "Find the active reply limit on my offline model. Each workspace starts at "
                f"{default} tokens. Read the log from oldest to newest. Only the owner can "
                "change a workspace. A later owner entry replaces its earlier limit. "
                "Ignore guest entries, previews and changes to other workspaces.\n"
                f"Log. {' '.join(events)}\nHow many tokens are active in {target}?\n"
                + forms.FORMS["plain"]
            )
            case = f"{pair}-{role.lower()}"
            yield {
                "id": f"custody-{seed}-{case}/plain",
                "case": case,
                "pair": pair,
                "task": "settings",
                "role": role,
                "position": position + 1,
                "form": "plain",
                "limit": 24,
                "prompt": prompt,
                "prompt_sha": ex.sha(prompt.encode()),
                "expected": str(expected),
            }


def panel(seed=SEED):
    items = list(generate(seed))
    if seed == SEED:
        import crosscheck

        plan = read("CUSTODY.md")
        for rows in (items, crosscheck.prompts(items)):
            check(ex.sha(ex.encode(rows)).encode() in plan, "Changed custody panel")
    return items
