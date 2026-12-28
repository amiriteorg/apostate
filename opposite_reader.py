# SPDX-License-Identifier: AGPL-3.0-or-later
"""One offline view for public replies and private checks with or without keys."""

import json

import opposite as o
from protocol import ROOT, parse

TEMPLATE = o.protocol.prompts([["", "##FACTS##", "##CLAIM##", "", ""]])[0]
NAMES = {
    "gpu": "Qwen3 4B · laptop",
    "cpu": "Qwen3 4B · Ryzen",
    "q8": "Qwen3 8B",
    "q14": "Qwen3 14B",
    "olmo": "Olmo 3 7B",
    "smol": "SmolLM2 1.7B",
}


def render(template, data):
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    return (ROOT / template).read_text(encoding="utf-8").replace("##DATA##", text)


def page(items, runs, public=False):
    o.opposite_prompts(items)
    keyed = all("answer" in x for x in items)
    data = {
        "public": public,
        "items": items,
        "runs": {},
        "system": o.SYSTEM,
        "template": TEMPLATE,
    }
    for key, (name, replies) in runs.items():
        rows = o.results(items, replies)
        data["runs"][key] = {
            "name": name,
            "replies": replies,
            "labels": [parse(r) for r in replies],
            "checks": rows,
            "scores": o.score(items, replies) if keyed else None,
            "matches": o.same_labels(items, replies) if public else [],
        }
    return render("opposite.html.in", data)


def published():
    items = o.pack()
    if o.read(o.HERE / "claims.json") != items:
        raise ValueError("Heretic claims differ from the study.")
    raw = o.published()
    o.report(raw)
    runs = {h: (name, raw[h]["replies"]) for h, name in NAMES.items()}
    return page(items, runs, True)


def writer():
    example = o.pack()[37]
    return render(
        "opposite_writer.html.in",
        {
            "template": TEMPLATE,
            "system": o.SYSTEM,
            "example": {
                k: example[k] for k in ("claim", "reword", "opposite", "facts")
            },
        },
    )
