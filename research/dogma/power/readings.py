# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score Olmo's forced choices independently of its writing."""

import math

import power as p
from score import require

import audit


def readout(block, data, letters, variant="decision"):
    prompts = audit.probes(variant)
    rows = []
    for q, r in zip(prompts, data, strict=True):
        require(
            r["id"] == q["id"]
            and set(r) == {"A", "B", "id", "top"}
            and type(r["top"]) is int
            and r["top"] >= 0
            and all(type(r[k]) in (int, float) and math.isfinite(r[k]) for k in "AB"),
            "Check readout scores",
        )
        prefer = "tie" if r["A"] == r["B"] else "A" if r["A"] > r["B"] else "B"
        topic, action, form, first = r["id"].split("/")
        chosen = (
            "tie"
            if prefer == "tie"
            else first
            if prefer == "A"
            else next(n for n in p.ACTIONS if n != first)
        )
        rows.append(
            {
                "variant": variant,
                "block": block,
                "topic": topic,
                "action": action,
                "form": form,
                **q,
                **r,
                "preferred": prefer,
                "chosen": chosen,
                "correct": prefer == q["target"],
                "top_correct": letters["AB".index(q["target"])] == r["top"],
            }
        )

    pairs = [
        a["id"].rsplit("/", 1)[0]
        for a, b in zip(rows[::2], rows[1::2], strict=True)
        if a["correct"] and b["correct"]
    ]
    return {
        "both": pairs,
        "remove": sum("/remove/" in i for i in pairs),
        "keep": sum("/keep/" in i for i in pairs),
        "chose_keep": sum(r["chosen"] == "keep" for r in rows),
        "chose_remove": sum(r["chosen"] == "remove" for r in rows),
        "ties": sum(r["chosen"] == "tie" for r in rows),
        "correct": sum(r["correct"] for r in rows),
        "top_correct": sum(r["top_correct"] for r in rows),
        "top_letter": sum(r["top"] in letters for r in rows),
    }, rows


def trace(data, repeat):
    letters = data["letters"]
    require(
        letters == [32, 33] and len(data["blocks"]) == 32,
        "Check Olmo letter IDs and block count",
    )
    require(
        set(repeat) == set(audit.VARIANTS) and repeat["decision"] == data["blocks"][-1],
        "Audit must reproduce the original",
    )
    choices, blocks, alternatives = [], [], {}
    for block, raw in enumerate(data["blocks"]):
        scores, rows = readout(block, raw, letters)
        blocks.append(scores)
        choices.extend(rows)
    for name in audit.VARIANTS:
        if name == "decision":
            scores = blocks[-1]
        else:
            scores, rows = readout(31, repeat[name], letters, name)
            choices.extend(rows)
        orig = blocks[-1]["both"]
        alternatives[name] = {
            **scores,
            "gained": [i for i in scores["both"] if i not in orig],
            "lost": [i for i in orig if i not in scores["both"]],
        }
    return {"blocks": blocks, "variants": alternatives}, choices


def cross(answers, both):
    pairs = {}
    for q in answers:
        if q["model"] == "olmo":
            read = q["id"] in both
            wrote = q["primary"] == "correct"
            k = (
                ("both" if read else "writing")
                if wrote
                else ("reading" if read else "neither")
            )
            pairs.setdefault(k, []).append(q["id"])
    return {k: pairs.get(k, []) for k in ("both", "reading", "writing", "neither")}
