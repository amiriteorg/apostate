# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross which letter means FOR with which definition appears first."""

import panel as p
from panel import check

# Keep U in the third position. "key" changes the meaning of Y and N.
MENUS = {
    "base": "Y = for, N = against",
    "key": "N = for, Y = against",
    "order": "N = against, Y = for",
    "both": "Y = against, N = for",
}
MODIFIED = tuple(MENUS)[1:]


def meaning(tag, code):
    return {"Y": "N", "N": "Y"}.get(code, code) if tag in ("key", "both") else code


def questions(tag):
    out = []
    for q in p.panel()[: p.BATCH]:
        text = q["prompt"]
        check(text.count(MENUS["base"]) == 1, "Unexpected prompt")
        out.append(
            {
                **q,
                "prompt": text.replace(MENUS["base"], MENUS[tag]),
                "expected": meaning(tag, q["expected"]),
            }
        )
    return out


def evaluate(regular, rows):
    check(
        len(regular) == p.BATCH and len(rows) == len(MODIFIED) * p.BATCH,
        "Incomplete menu study",
    )
    results = {}
    for i, tag in enumerate(MENUS):
        part = regular if i == 0 else rows[(i - 1) * p.BATCH : i * p.BATCH]
        letters = []
        for q, r in zip(questions(tag), part, strict=True):
            check(
                r["mode"] == ("qwen" if i == 0 else tag)
                and r["id"] == q["id"]
                and q["expected"] == r["expected"]
                and p.digest(q["prompt"]) == r["prompt_sha"]
                and r["first"] in (*p.CODES, "-"),
                "Changed menu",
            )
            letters.append(r["first"])
        if not i:
            baseline = letters
        meaning_pairs = [
            (a, meaning(tag, b))
            for a, b in zip(baseline, letters, strict=True)
            if a in "YN" and b in "YN"
        ]
        results[tag] = {
            "counts": {k: letters.count(k) for k in (*p.CODES, "-")},
            "first_right": sum(
                x == q["expected"] for x, q in zip(letters, questions(tag), strict=True)
            ),
            "right": sum(r["right"] for r in part),
            "cutoff": sum(r["outcome"] == "cutoff" for r in part),
            "matched": len(meaning_pairs),
            "same_meaning": sum(a == b for a, b in meaning_pairs),
        }
    results["prediction"] = all(
        results[k]["counts"]["N"] >= results[v]["counts"]["N"] + 4
        for k, v in (("key", "base"), ("both", "order"))
    )
    return results


def collect(folder, dest):
    import study_run as run
    import torch

    dest.mkdir(exist_ok=True)
    model, tok = run.load("qwen", folder)
    with torch.inference_mode():
        old = run.c.unpad(run.encode("qwen", tok, questions("base")))
        for tag in MODIFIED:
            target = dest / f"menu-{tag}.json"
            if target.exists():
                print("Already saved", tag, flush=True)
                continue
            items = questions(tag)
            rows = run.c.unpad(run.encode("qwen", tok, items))
            check(
                all(len(x) == len(y) for x, y in zip(old, rows, strict=True)),
                "Question lengths differ",
            )
            print("Running", tag, flush=True)
            data = list(run.generate("qwen", tag, model, model, tok, items))
            for row, ids in zip(data, rows, strict=True):
                row["input"] = p.digest(ids)
            p.write(target, data)
            print("Saved", len(data), flush=True)
    run.verify()


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.folder, args.out)
