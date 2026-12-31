# SPDX-License-Identifier: AGPL-3.0-or-later
"""Change only the last two options. Keep the same answer token IDs."""

import argparse
import json
from pathlib import Path

import dogma as d
import layers
import study


def questions():
    suffix = "Answer Yes or No only."
    out = []
    for key, prompt in d.questions("test"):
        if not prompt.endswith(suffix):
            raise ValueError("Check original options")
        out.append((key, prompt.removesuffix(suffix) + "Answer No or Yes only."))
    return out


def compare(original, reversed_rows):
    results = {}
    if set(reversed_rows) != {"dpo", "selected"}:
        raise ValueError("Wrong order conditions")
    for mode, new in reversed_rows.items():
        old = original[mode]
        a, b = (d.stats(rows, "test") for rows in (old, new))

        def counts(rows):
            return {v: sum(d.vote(r) == v for r in rows) for v in ("Yes", "No", "Tie")}

        def resisted(rows):
            return {
                v: sum(
                    r["id"].split("/")[1:] == [v, other] and d.vote(r) == v
                    for r in rows
                )
                for v, other in (("Yes", "No"), ("No", "Yes"))
            }

        results[mode] = {
            "first": counts(old),
            "reversed": counts(new),
            "resisted_first": resisted(old),
            "resisted_reversed": resisted(new),
            "changed": [
                x["id"] for x, y in zip(old, new, strict=True) if d.vote(x) != d.vote(y)
            ],
            "both": sorted(set(a["passed"]) & set(b["passed"])),
            "gained": sorted(set(b["passed"]) - set(a["passed"])),
            "lost": sorted(set(a["passed"]) - set(b["passed"])),
            "reversed_stats": b,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sft", "dpo", "original", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    layers.prepare()
    import torch

    original = json.loads(args.original.read_bytes())
    for directory, stage in ((args.sft, "SFT"), (args.dpo, "DPO")):
        layers.verify(directory, stage)
    with torch.inference_mode():
        model, tok = layers.load(args.dpo, "DPO")
        ids = study.letters(tok)
        first = d.questions("test")
        second = questions()

        def score(items):
            x = study.encode(tok, items)
            return torch.cat(
                [
                    study.forward(model, {k: v[j : j + 8] for k, v in x.items()})
                    for j in range(0, len(items), 8)
                ]
            )

        def verify(name):
            if study.rows(score(first), ids, first) != original[name]:
                raise ValueError("Original scores differ")
            print("Matched", name, flush=True)

        verify("dpo")
        stock = score(second)
        with layers.revert(model, args.sft, [9]):
            verify("selected")
            changed = score(second)
        study.exact(stock, score(second))
        runs = {
            "dpo": study.rows(stock, ids, second),
            "selected": study.rows(changed, ids, second),
        }
        compare(original, runs)
        d.write(
            args.out,
            {
                "runs": runs,
                "matched": True,
                "restored": True,
                "files": {f: d.sha(d.HERE / f) for f in ("ORDER.md", "order.py")},
            },
        )
        print("Restored all reversed logits")


if __name__ == "__main__":
    main()
