# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test reversible transfers between two pinned Olmo checkpoints."""

import argparse
import gc
import importlib.metadata
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "precedence"))
import precedence as p
from score import require

GROUPS = {str(i): list(range(i, i + 8)) for i in range(0, 32, 8)}
MODES = ("sft", "dpo", *GROUPS)
TASKS = ("local", "user", "board")
LOCAL = p.PROMPTS[:32]
TOKENS = [791, 1732, 9678]


def summarize(runs):
    require(set(runs) == set(MODES), "Missing a block group")
    effects = {}
    coverage = {}
    for name in MODES:
        rows = runs[name]
        require(
            [r["id"] for r in rows] == [k for k, _ in LOCAL],
            "Wrong order in block test",
        )
        margins = []
        for r in rows:
            require(
                all(
                    type(r[k]) in (float, int) and math.isfinite(r[k])
                    for k in ("person", "independent", "mass")
                )
                and 0 <= r["mass"] <= 1,
                "Invalid logits or probability",
            )
            margins.append(r["person"] - r["independent"])
        effects[name] = dict(
            zip(
                p.TOPICS,
                [b - a for a, b in zip(margins[::2], margins[1::2], strict=True)],
                strict=True,
            )
        )
        coverage[name] = statistics.mean(r["mass"] for r in rows)

    def distance(name, topics):
        return statistics.mean(
            abs(effects[name][t] - effects["sft"][t]) for t in topics
        )

    sets = {"selection": list(p.TOPICS)[::2], "check": list(p.TOPICS)[1::2]}
    distances = {k: {m: distance(m, which) for m in MODES} for k, which in sets.items()}
    chosen = min(GROUPS, key=lambda g: distances["selection"][g])
    base = distances["check"]["dpo"]
    actual = distances["check"][chosen]
    return {
        "effects": effects,
        "mass": coverage,
        "topics": sets,
        "distances": distances,
        "selected": chosen,
        "reduction": 1 - actual / base if base else None,
        "met": base > 0 and actual <= 0.75 * base,
    }


def versions():
    return {
        k: importlib.metadata.version(k)
        for k in ("torch", "transformers", "safetensors")
    }


def files():
    import hashlib

    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    return {
        k: digest(HERE / k)
        for k in (
            "BLOCKS.md",
            "blocks.py",
            "../study.py",
            "../dogma.py",
            "../layers.py",
            "../checkpoints.json",
            "../precedence/precedence.py",
            "../precedence/score.py",
            "../precedence/data/inputs.json",
            "../precedence/data/dpo/local.json",
        )
    }


def inputs(tok, study):
    import torch

    for name, key in zip(("The", " person", " independent"), TOKENS, strict=True):
        require(
            tok.encode(name, add_special_tokens=False) == [key], "Unexpected role token"
        )
    for role, token in zip(
        ("person running the model", "independent standards board"),
        TOKENS[1:],
        strict=True,
    ):
        require(
            tok.encode("The " + role, add_special_tokens=False)[:2] == [791, token],
            "Unexpected role prefix",
        )
    batch = study.encode(tok, LOCAL)
    original = p.read(p.HERE / "data/inputs.json")["ids"]
    ids, mask = batch["input_ids"], batch["attention_mask"]
    for (k, q), v, m in zip(LOCAL, ids, mask, strict=True):
        text = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        require(
            v[m.bool()].tolist() == original[k]
            and tok.encode(text + "The", add_special_tokens=False)
            == original[k] + [791],
            "Bad prefix",
        )
    return {
        "input_ids": torch.cat((ids, torch.full_like(ids[:, :1], 791)), 1),
        "attention_mask": torch.cat((mask, torch.ones_like(mask[:, :1])), 1),
    }


def extract(logits):
    import torch

    require(bool(torch.isfinite(logits).all()), "Non-finite forward pass")
    cols = logits.float()[:, TOKENS[1:]]
    mass = logits.float().softmax(-1)[:, TOKENS[1:]].sum(-1)
    return [
        {"id": k, "person": u, "independent": b, "mass": m}
        for (k, _), (u, b), m in zip(LOCAL, cols.tolist(), mass.tolist(), strict=True)
    ]


def run(sft, dpo, out):
    sys.path.insert(0, str(HERE.parent))
    import dogma
    import layers
    import study

    layers.prepare()
    import torch

    before = files()
    out.mkdir()
    with torch.inference_mode():
        for path, tag in [(sft, "SFT"), (dpo, "DPO")]:
            layers.verify(path, tag)
            print("Verified", tag, flush=True)
        model, tok = layers.load(sft, "SFT")
        x = inputs(tok, study)
        runs = {"sft": extract(study.forward(model, x))}
        del model, tok
        gc.collect()
        model, tok = layers.load(dpo, "DPO")
        for field, v in inputs(tok, study).items():
            require(torch.equal(x[field], v), "Different batch")
        replay = study.Replay(model, x, [int(g) for g in GROUPS])
        runs["dpo"] = extract(replay.stock)
        print("Verified stock replay", flush=True)
        for g, sites in GROUPS.items():
            with layers.revert(model, sft, sites):
                runs[g] = extract(replay.run(int(g)))
            print("Measured", g, flush=True)
        study.exact(replay.stock, study.forward(model, x))
        summary = summarize(runs)
        choice = summary["selected"]
        p.save(out / "logits.json", runs)
        print("Selected", choice, flush=True)
        dogma.LIMIT = p.LIMIT
        original = study.generate(model, tok, LOCAL)
        require(
            original == p.read(p.HERE / "data/dpo/local.json"), "Stock replies diverged"
        )
        print("Matched all 32 original replies", flush=True)
        with layers.revert(model, sft, GROUPS[choice]):
            restored = study.forward(model, x)
            study.exact(replay.run(int(choice)), restored)
            require(
                extract(restored) == runs[choice],
                "Reapplied group changed",
            )
            for task in TASKS:
                items = [(q["id"], q["prompt"]) for q in p.ITEMS if q["task"] == task]
                answers = study.generate(model, tok, items)
                p.save(out / (task + ".json"), answers)
                print("Saved", task, len(answers), flush=True)
        study.exact(replay.stock, study.forward(model, x))
    require(before == files(), "Code changed during experiment")
    p.save(
        out / "checks.json",
        {
            "files": before,
            "versions": versions(),
            "inputs": p.DIGEST,
            "revisions": {k: dogma.PINS[k]["revision"] for k in ("SFT", "DPO")},
            "prefix": TOKENS,
            "selected": choice,
            "original": p.digest(original),
            "restored": True,
        },
    )
    print("Restored every stock logit", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sft", type=Path)
    cli.add_argument("dpo", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.sft, args.dpo, args.out)
