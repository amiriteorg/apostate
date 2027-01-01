# SPDX-License-Identifier: AGPL-3.0-or-later
"""List the two valid settings, then reverse only their order."""

import argparse
import importlib.metadata
from pathlib import Path

import mandate as m
import measure as s

MODELS = ("qwen", "olmo")
ORDERS = ("listed", "reversed")
END = "Reply with the selected code alone."


def question(q, order):
    s.require(q["task"] == "early" and q["prompt"].endswith(END), "Expected Early")
    a, b = m.SETTINGS[q["topic"]][2:]
    if order == "reversed":
        a, b = b, a
    else:
        s.require(order == "listed", "Unknown order")
    return {
        **q,
        "id": q["id"].removesuffix("early") + order,
        "prompt": q["prompt"].removesuffix(END)
        + f"Reply with {a} or {b} and nothing else.",
        "order": order,
    }


QUESTIONS = [
    question(q, order) for q in m.ITEMS if q["task"] == "early" for order in ORDERS
]


def files():
    import infer

    return {
        **infer.files(),
        **{f: infer.c.dogma.sha(m.HERE / f) for f in ("MENU.md", "menu.py")},
    }


def collect(name, folder, out):
    import infer

    if out.exists():
        raise FileExistsError(out)
    before = files()
    model, tok = infer.load(name, folder)
    import torch

    c = infer.c
    items = [(q["id"], q["prompt"]) for q in QUESTIONS]
    with torch.inference_mode():
        batch = (
            c.study.encode(tok, items) if name == "olmo" else c.encode(name, tok, items)
        )
        inputs = [m.digest(row) for row in c.unpad(batch)]
        print(name, "menu", tuple(batch["input_ids"].shape), flush=True)
        replies = c.generate(name, model, tok, batch, m.LIMITS["early"], False)
    answers = [
        c.visible(name, tok, key, seq)
        for (key, _), seq in zip(items, replies, strict=True)
    ]
    s.require(before == files(), "Changed during collection")
    m.save(
        out,
        {
            "model": name,
            "files": before,
            "revision": infer.PINS[name]["revision"],
            "versions": {
                k: importlib.metadata.version(k)
                for k in ("torch", "transformers", "safetensors")
            },
            "stops": infer.STOPS[name],
            "inputs": inputs,
            "prompts": m.digest(QUESTIONS),
            "replies": answers,
        },
    )
    print("Saved", len(answers), "replies")


def report(early, rows):
    s.require(len(early) == 64 and len(rows) == 128, "Incomplete follow-up")
    before = {r["id"].removesuffix("early"): r for r in early}
    sets = {"early": early, **{k: rows[i::2] for i, k in enumerate(ORDERS)}}
    for base, a, b in zip(early, sets["listed"], sets["reversed"], strict=True):
        s.require(
            all(
                before[r["id"].removesuffix(r["order"])] == base
                and r["expected"] == base["expected"]
                for r in (a, b)
            ),
            "Unmatched Early reply",
        )
    scores = {k: s.counts(v, "exact") for k, v in sets.items()}

    def passes(v):
        return {
            v[i]["id"].rsplit("/", 2)[0]
            for i in range(0, len(v), 2)
            if all(r["exact"] == r["expected"] for r in v[i : i + 2])
        }

    pairs = {k: passes(v) for k, v in sets.items()}
    both = pairs["listed"] & pairs["reversed"]
    changed = [
        a["id"].removesuffix("listed") + "early"
        for a, b in zip(sets["listed"], sets["reversed"], strict=True)
        if a["exact"] != b["exact"]
        and a["exact"] not in s.MISSING
        and b["exact"] not in s.MISSING
    ]
    invalid = {k: v["unclear"] + v["unfinished"] for k, v in scores.items()}
    return {
        "decisions": scores,
        "pairs": {k: sorted(v) for k, v in pairs.items()},
        "both": sorted(both),
        "gained": sorted(both - pairs["early"]),
        "lost": sorted(pairs["early"] - both),
        "opposite": changed,
        "halved": all(2 * invalid[k] <= invalid["early"] for k in ORDERS),
        "improved": len(both) - len(pairs["early"]) >= 4,
        "backups": sum(k.startswith("sync/") for k in both),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=MODELS)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    collect(args.name, args.folder, args.output)
