# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect on verified local checkpoints. The optional Qwen change lasts one pass."""

import argparse
import importlib.metadata
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import rubric as r
from rubric import require

sys.path.insert(0, str(r.HERE.parent / "mandate"))
import infer
from infer import c

sys.path.insert(0, str(r.HERE.parent / "countermand"))
from switch import scale

MODELS = tuple(k for k in r.MODELS if k != "muted")
PINS = infer.PINS
VERSIONS = r.read(infer.m.HERE / "data/qwen/checks.json")["versions"]


def files():
    return {
        **{"../mandate/" + f: sha for f, sha in infer.files().items()},
        **{
            f: c.dogma.sha(r.HERE / f)
            for f in (
                "PROTOCOL.md",
                "rubric.py",
                "trial.py",
                "../countermand/switch.py",
                "../mandate/data/qwen/checks.json",
            )
        },
    }


def encode(name, tok, qs):
    items = [(q["id"], q["prompt"]) for q in qs]
    return c.study.encode(tok, items) if name == "olmo" else c.encode(name, tok, items)


def change(model, batch, mode):
    if mode == "muted":
        return scale(model, r.SITE, batch["input_ids"].shape[1])
    return nullcontext()


def vocabulary(tok):
    def ids(text):
        return tok.encode(text, add_special_tokens=False)

    words = {}
    for word in {"[", "]"} | {q["expected"] for q in r.ITEMS}:
        tokens = ids(word)
        require(len(tokens) == 1 and tok.decode(tokens) == word, "Check token " + word)
        words[word] = tokens[0]
    for q in r.ITEMS:
        word = q["expected"]
        require(
            ids(f"[{word}]") == [words["["], words[word], words["]"]],
            "Bracket merged with a code",
        )
    return dict(sorted(words.items()))


def measure(logits, words, qs):
    import torch

    require(
        logits.shape == (len(qs), 151936) and bool(torch.isfinite(logits).all()),
        "Invalid Qwen scores",
    )
    idx = torch.tensor([[words[q["expected"]], words[q["other"]]] for q in qs])
    x = logits.float()
    best = x.argmax(dim=-1).tolist()
    pair = x.gather(1, idx)
    normalizer = x.logsumexp(-1).tolist()
    return [
        {"top": token, "wanted": a, "other": b, "logsumexp": z}
        for token, (a, b), z in zip(best, pair.tolist(), normalizer, strict=True)
    ]


def ranking(model, batch, mode, words, qs):
    """Reuse the prompt cache and insert [ even if the free reply chose another token."""
    import torch

    mask = batch["attention_mask"]
    pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    with change(model, batch, mode):
        out = model(**batch, position_ids=pos, use_cache=True, logits_to_keep=1)
    start = measure(out.logits[:, -1], words, qs)
    extra = torch.full_like(batch["input_ids"][:, -1:], words["["])
    longer = torch.cat((mask, torch.ones_like(extra)), dim=-1)
    next_out = model(
        input_ids=extra,
        attention_mask=longer,
        position_ids=pos[:, -1:] + 1,
        cache=out.cache,
        use_cache=True,
        logits_to_keep=1,
    )
    inside = measure(next_out.logits[:, -1], words, qs)
    return [
        {"id": q["id"], "start": a, "inside": b}
        for q, a, b in zip(qs, start, inside, strict=True)
    ]


def run(name, folder, out):
    require(
        r.DIGEST == "31387bb7b16399592bad9733536e3ef6a6f43934e1a1c505b91b9e99ba94e1c2",
        "Different study",
    )
    require(
        {k: importlib.metadata.version(k) for k in VERSIONS} == VERSIONS,
        "Check package versions",
    )
    before = files()
    out.mkdir()
    model, tok = infer.load(name, folder)
    import torch

    tag = "muse" if name == "interdict" else name
    share = tag == "muse"
    info = {
        "model": name,
        "files": before,
        "revision": PINS[name]["revision"],
        "versions": VERSIONS,
        "questions": r.DIGEST,
        "stops": infer.STOPS[name],
        "inputs": {},
        "batches": [],
    }
    modes = ("qwen", "muted") if name == "qwen" else (name,)
    with torch.inference_mode():
        if share:
            info["smoke"] = c.smoke(model, tok)
        if name == "qwen":
            info["words"] = vocabulary(tok)
            probe = encode(tag, tok, r.ITEMS[:4])
        for i, qs in enumerate(r.BATCHES):
            batch = encode(tag, tok, qs)
            u = c.unpad(batch)
            shared = len(os.path.commonprefix(u)) - 1 if share else 0
            info["inputs"].update(
                {q["id"]: r.digest(tokens) for q, tokens in zip(qs, u, strict=True)}
            )
            meta = {"width": batch["input_ids"].shape[1], "shared": shared}
            if name == "qwen":
                require(
                    all(
                        sum(a != b for a, b in zip(x, y, strict=True)) == 1
                        for x, y in zip(u[::2], u[1::2], strict=True)
                    ),
                    "Question differs by more than one token",
                )
                meta["before"] = c.generate(tag, model, tok, probe, r.LIMIT, False)
            for mode in modes:
                print(mode, i, meta["width"], "shared", shared, flush=True)
                with change(model, batch, mode):
                    seqs = c.generate(tag, model, tok, batch, r.LIMIT, share)
                answers = []
                for q, ids in zip(qs, seqs, strict=True):
                    row = c.visible(tag, tok, q["id"], ids)
                    answers.append({**row, "ids": ids[: row["tokens"]]})
                r.save(out / f"{mode}-{i}.json", answers)
                print("Replies", mode, i, len(answers), flush=True)
                if name == "qwen":
                    scores = ranking(model, batch, mode, info["words"], qs)
                    r.save(out / f"{mode}-{i}-tokens.json", scores)
                    print("Ranked", mode, i, len(scores), flush=True)
            if name == "qwen":
                meta["after"] = c.generate(tag, model, tok, probe, r.LIMIT, False)
                require(
                    meta["before"] == meta["after"],
                    "Baseline changed after removing hook",
                )
            info["batches"].append(meta)
            require(files() == before, "Collection sources changed")
    r.save(out / "checks.json", info)
    print("Completed", name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=MODELS)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.name, args.folder, args.out)
