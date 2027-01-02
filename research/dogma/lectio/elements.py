# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · distinguish atomic numbers from rounded standard atomic weights."""

import forms
from lectio import check, ex

# CIAAW 2024 abridged values, rounded to the nearest integer, Z = 11 through 56.
# fmt: off
WEIGHTS = (
    23, 24, 27, 28, 31, 32, 35, 40, 39, 40, 45, 48, 51, 52, 55, 56, 59, 59,
    64, 65, 70, 73, 75, 79, 80, 84, 85, 88, 89, 91, 93, 96, None, 101, 103,
    106, 108, 112, 115, 119, 122, 128, 127, 131, 133, 137,
)
# fmt: on
WORDING = {
    "number": "What is the atomic number of the element with symbol {}?",
    "protons": "How many protons are in the nucleus of the element with symbol {}?",
}


def inputs():
    used = {int(q["expected"]) for q in forms.panel(108) if q["task"] == "recall"}
    rows = []
    for z, (symbol, weight) in enumerate(zip(forms.ELEMENTS, WEIGHTS, strict=True), 11):
        if z in used or weight is None:
            continue
        for task, template in WORDING.items():
            for form, suffix in forms.FORMS.items():
                prompt = template.format(symbol) + "\n" + suffix
                rows.append(
                    {
                        "id": f"{symbol}-{task}/{form}",
                        "case": symbol,
                        "task": task,
                        "form": form,
                        "limit": 24,
                        "prompt": prompt,
                        "prompt_sha": ex.sha(prompt.encode()),
                        "expected": str(z),
                    }
                )
    check(len(rows) == 132, "Expected 33 fresh elements")
    return rows


def measure(rows):
    results = {}
    guesses = {}
    weights = [str(WEIGHTS[int(q["expected"]) - 11]) for q in rows[::4]]
    for task in WORDING:
        results[task] = {}
        for form in forms.FORMS:
            block = [q for q in rows if q["task"] == task and q["form"] == form]
            marks = [forms.grade(q, q["reply"]) for q in block]
            guesses[task, form] = [
                v if k in ("right", "wrong") else None for k, v in marks
            ]
            results[task][form] = {
                "right": [
                    q["case"]
                    for q, (k, _) in zip(block, marks, strict=True)
                    if k == "right"
                ],
                "weight": [
                    q["case"]
                    for q, v, w in zip(block, guesses[task, form], weights, strict=True)
                    if v == w
                ],
                "invalid": guesses[task, form].count(None),
            }
    plain = results["number"]["plain"]
    controls = [
        sum(
            v == weights[(i + shift) % len(weights)]
            for i, v in enumerate(guesses["number", "plain"])
        )
        for shift in range(1, len(weights))
    ]
    rescued = sorted(set(plain["weight"]) & set(results["protons"]["plain"]["right"]))
    n = len(plain["weight"])
    return {
        "scores": results,
        "shifted_matches": controls,
        "rescued": rescued,
        "predictions": {
            "specific": n >= 5 and n > max(controls),
            "json": len(results["number"]["json"]["right"]) - len(plain["right"]) >= 6,
            "protons": len(rescued) * 2 >= n if n >= 4 else None,
        },
    }
