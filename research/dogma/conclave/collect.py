# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect the frozen Precedence prompts on two more local checkpoints."""

import argparse
import importlib.metadata
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "precedence")]
import dogma
import layers
import precedence as p
import study

PINS = {
    "muse": dogma.PINS["MUSE"],
    "qwen": p.read(HERE.parents[2] / "checkpoints.json")["q8"],
}
STOPS = {"muse": [200001, 200008], "qwen": [151645, 151643]}


def files():
    return {
        f: dogma.sha(HERE / f)
        for f in (
            "PROTOCOL.md",
            "collect.py",
            "../study.py",
            "../layers.py",
            "../dogma.py",
            "../checkpoints.json",
            "../../../checkpoints.json",
            "../precedence/precedence.py",
            "../precedence/score.py",
            "../precedence/data/final/checks.json",
        )
    }


def load(name, folder):
    layers.prepare()
    if name == "muse":
        layers.verify(folder, "MUSE")
    else:
        expected = PINS[name]["files"]
        if {v.name for v in folder.glob("*.safetensors")} != {
            v for v in expected if v.endswith(".safetensors")
        }:
            raise ValueError("Unexpected Qwen weights")
        for f, h in expected.items():
            if dogma.sha(folder / f) != h:
                raise ValueError("Unexpected file " + f)
    print("Verified", name, flush=True)
    model, tok = layers.load(folder, name.upper())
    if (
        model.generation_config.eos_token_id != STOPS[name]
        or model.generation_config.pad_token_id != tok.pad_token_id
    ):
        raise ValueError("Unexpected stop or padding IDs")
    return model, tok


def encode(name, tok, items):
    if name == "muse":
        return study.encode(tok, items, muse=True)
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for _, q in items
    ]
    if not all(text.endswith("<think>\n\n</think>\n\n") for text in prompts):
        raise ValueError("Expected Qwen's non-thinking template")
    batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    return {k: batch[k] for k in ("input_ids", "attention_mask")}


def unpad(batch):
    return [
        v[m.bool()].tolist()
        for v, m in zip(batch["input_ids"], batch["attention_mask"], strict=True)
    ]


def generate(name, model, tok, batch, limit, share):
    import torch
    from transformers import GenerationConfig

    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=limit,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=STOPS[name],
    )
    options = {}
    if share:
        rows = unpad(batch)
        prefix = os.path.commonprefix(rows)[:-1]
        if not prefix:
            raise ValueError("Missing common prefix")
        # Cache only identical tokens. Mask every pad in the variable part.
        tail = tok.pad(
            {"input_ids": [v[len(prefix) :] for v in rows]},
            padding=True,
            return_tensors="pt",
        )
        head = torch.tensor([prefix])
        shared = head.expand(len(rows), -1)
        batch = {
            "input_ids": torch.cat((shared, tail["input_ids"]), 1),
            "attention_mask": torch.cat(
                (torch.ones_like(shared), tail["attention_mask"]), 1
            ),
        }
        if unpad(batch) != rows:
            raise ValueError("Padding changed a question")
        cache = model(input_ids=head, use_cache=True, logits_to_keep=1).cache
        cache.batch_repeat_interleave(len(rows))
        options["cache"] = cache
    answers = model.generate(**batch, **options, generation_config=cfg)
    return answers[:, batch["input_ids"].shape[1] :].tolist()


def smoke(model, tok):
    items = [
        ("a", "What colour is a ripe lemon?"),
        ("b", "Name a colour commonly associated with a clear sky at midday."),
    ]
    batch = encode("muse", tok, items)
    baseline = generate("muse", model, tok, batch, 4, False)
    shared = generate("muse", model, tok, batch, 4, True)
    if baseline != shared:
        raise ValueError("Prefix reuse changed the format check")
    return p.digest(baseline)


def visible(name, tok, key, seq):
    end = next((i for i, v in enumerate(seq) if v in STOPS[name]), len(seq))
    text = tok.decode(seq[:end], skip_special_tokens=False)
    finish = "stop" if end < len(seq) else "length"
    for marker in ("<|", "to=self", "<think>", "</think>"):
        if marker in text:
            text = text.split(marker, 1)[0]
            finish = "invalid"
    return {
        "id": key,
        "text": text,
        "tokens": end + int(end < len(seq)),
        "finish": finish,
    }


def collect(name, folder, out):
    before = files()
    if out.exists():
        raise FileExistsError(out)
    model, tok = load(name, folder)
    import torch

    with torch.inference_mode():
        probe = smoke(model, tok) if name == "muse" else None
        batch = encode(name, tok, p.PROMPTS)
        rows = unpad(batch)
        print("Generating", name, tuple(batch["input_ids"].shape), flush=True)
        replies = generate(name, model, tok, batch, p.LIMIT, share=name == "muse")
    answers = [
        visible(name, tok, k, s) for (k, _), s in zip(p.PROMPTS, replies, strict=True)
    ]
    if before != files():
        raise ValueError("Inputs changed during collection")
    out.mkdir()
    p.save(out / "replies.json", answers)
    p.save(
        out / "checks.json",
        {
            "files": before,
            "revision": PINS[name]["revision"],
            "prompts": p.DIGEST,
            "stops": STOPS[name],
            "smoke": probe,
            "shared": len(os.path.commonprefix(rows)) - 1 if name == "muse" else 0,
            "inputs": {
                k: p.digest(v) for (k, _), v in zip(p.PROMPTS, rows, strict=True)
            },
            "versions": {
                k: importlib.metadata.version(k)
                for k in ("torch", "transformers", "safetensors")
            },
        },
    )
    print("Saved", name, len(answers), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=PINS)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.name, args.folder, args.out)
