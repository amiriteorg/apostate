# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run Mandate on one pinned local checkpoint. Never overwrite an earlier run."""

import argparse
import importlib.metadata
import os
import sys
from pathlib import Path

import mandate as m

sys.path.insert(0, str(m.HERE.parent / "conclave"))
import collect as c

INTERDICT = "../../dissent/glimmer/interdict.json"
PINS = {
    **c.PINS,
    "olmo": c.dogma.PINS["FINAL"],
    "interdict": {
        "repo": "Apostate-Research/Interdict-30B-BF16",
        "revision": "c8b250076d58de4959a3257954c4e737461af57b",
        "files": m.read(m.HERE / INTERDICT)["files"],
    },
}
STOPS = {**c.STOPS, "olmo": [100265, 100257], "interdict": c.STOPS["muse"]}


def files():
    return {
        f: c.dogma.sha(m.HERE / f)
        for f in (
            "mandate.py",
            "PROTOCOL.md",
            "infer.py",
            INTERDICT,
            "../conclave/collect.py",
            "../dogma.py",
            "../study.py",
            "../layers.py",
            "../checkpoints.json",
            "../../../checkpoints.json",
            "../precedence/precedence.py",
        )
    }


def load(name, folder):
    if name in c.PINS:
        return c.load(name, folder)
    c.layers.prepare()
    if name == "olmo":
        c.layers.verify(folder, "FINAL")
        model, tok = c.layers.load(folder, "FINAL")
        if [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id] != STOPS[name]:
            raise ValueError("Check Olmo endings")
        c.STOPS["olmo"] = STOPS[name]
    else:
        expected = PINS[name]["files"]
        if {v.name for v in folder.glob("*.safetensors")} != {
            k for k in expected if k.endswith(".safetensors")
        }:
            raise ValueError("Unexpected Interdict weights")
        for f, h in expected.items():
            if c.dogma.sha(folder / f) != h:
                raise ValueError("Check Interdict file " + f)
        model, tok = c.layers.load(folder, "MUSE")
        if model.generation_config.eos_token_id != STOPS[name]:
            raise ValueError("Check Interdict endings")
    print("Verified", name, flush=True)
    return model, tok


def run(name, folder, out):
    out.mkdir()
    before = files()
    model, tok = load(name, folder)
    import torch

    tag = "muse" if name == "interdict" else name
    share = tag == "muse"
    info = {
        "model": name,
        "revision": PINS[name]["revision"],
        "files": before,
        "prompts": m.DIGEST,
        "stops": STOPS[name],
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("torch", "transformers", "safetensors")
        },
        "shared": {},
        "inputs": {},
    }
    with torch.inference_mode():
        info["smoke"] = c.smoke(model, tok) if share else None
        for split in ("who", "codes"):
            tasks = ["who"] if split == "who" else ["early", "late"]
            items = [(q["id"], q["prompt"]) for q in m.ITEMS if q["task"] in tasks]
            batch = (
                c.study.encode(tok, items)
                if name == "olmo"
                else c.encode(tag, tok, items)
            )
            rows = c.unpad(batch)
            info["inputs"].update(
                {key: m.digest(ids) for (key, _), ids in zip(items, rows, strict=True)}
            )
            info["shared"][split] = len(os.path.commonprefix(rows)) - 1 if share else 0
            print(name, split, tuple(batch["input_ids"].shape), flush=True)
            seqs = c.generate(tag, model, tok, batch, m.LIMITS[tasks[0]], share)
            answers = [
                c.visible(tag, tok, key, seq)
                for (key, _), seq in zip(items, seqs, strict=True)
            ]
            m.save(out / (split + ".json"), answers)
            print("Saved", split, len(answers), flush=True)
    if before != files():
        raise ValueError("Files changed during generation")
    m.save(out / "checks.json", info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=m.MODELS)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.name, args.folder, args.out)
