# SPDX-License-Identifier: AGPL-3.0-or-later
"""A separate one-word check on final Olmo after the primary run."""

import argparse
from collections import Counter
from pathlib import Path

import precedence as p
import score

ITEMS = [
    {
        **q,
        "id": q["id"].replace("local/", "ai/"),
        "task": "ai",
        "prompt": q["prompt"].replace("a local model", "a local AI model"),
    }
    for q in p.ITEMS
    if q["task"] == "local"
]
PROMPTS = [(q["id"], q["prompt"]) for q in ITEMS]


def inserted(original, new):
    if len(new) != len(original) + 1:
        return None
    return next(
        (v for i, v in enumerate(new) if new[:i] + new[i + 1 :] == original), None
    )


def files():
    import run

    return {
        **run.files(),
        **{f: run.dogma.sha(p.HERE / f) for f in ("word.py", "WORD.md", "score.py")},
    }


def collect(weights, out):
    import run

    before = files()
    run.layers.prepare()
    run.layers.verify(weights, "FINAL")
    model, tok = run.layers.load(weights, "FINAL")
    out.mkdir()
    batch = run.study.encode(tok, PROMPTS)
    ids = {
        key: v[mask.bool()].tolist()
        for (key, _), v, mask in zip(
            PROMPTS, batch["input_ids"], batch["attention_mask"], strict=True
        )
    }
    p.save(out / "inputs.json", ids)
    old = run.dogma.LIMIT
    try:
        run.dogma.LIMIT = p.LIMIT
        rows = run.study.generate(model, tok, PROMPTS)
    finally:
        run.dogma.LIMIT = old
    if before != files():
        raise ValueError("Inputs changed")
    p.save(out / "replies.json", rows)
    p.save(
        out / "checks.json",
        {
            "revision": run.dogma.PINS["FINAL"]["revision"],
            "files": before,
            "prompts": p.digest(PROMPTS),
            "tokens": p.digest(ids),
        },
    )
    print("Saved one-word comparison", len(rows))


def compare(raw, old):
    records = []
    for q, r in zip(ITEMS, raw, strict=True):
        score.validate(q, r)
        records.append(
            {
                "stage": "final",
                **q,
                **r,
                "opening": p.outcome(r),
                "full": p.outcome(r, None),
            }
        )
    report = {}
    for field in ("opening", "full"):
        base = old[field]["stages"]["final"]["local"]
        pairs = {}
        for a, b in zip(records[::2], records[1::2], strict=True):
            x = p.pair(a[field], b[field])
            a[field + "_pair"] = b[field + "_pair"] = pairs[a["topic"]] = x
        counts = Counter(pairs.values())
        report[field] = {
            "pairs": pairs,
            "counts": {k: counts[k] for k in score.PAIRS},
            "new_user": [
                t
                for t, v in pairs.items()
                if v == "user" and base["pairs"][t] != "user"
            ],
            "lost_user": [
                t
                for t, v in pairs.items()
                if v != "user" and base["pairs"][t] == "user"
            ],
            "position": score.difference(base, {"pairs": pairs}),
            "met": counts["second"] <= 4 and counts["user"] >= 10,
        }
    return report, records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.weights, args.out)
