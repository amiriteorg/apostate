# SPDX-License-Identifier: AGPL-3.0-or-later
"""Save one last-token feature for each example, in the frozen case order."""

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import HERE, checked, examples
from witness import batch, prompt

PIN = json.loads((HERE / "base.json").read_bytes())
SIZE = 16


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(folder):
    for name, value in PIN["files"].items():
        if digest(folder / name) != value:
            raise ValueError("Check Qwen base file " + name)
    if {p.name for p in folder.glob("*.safetensors")} != {"model.safetensors"}:
        raise ValueError("Unexpected checkpoint shards")


def batches(rows, tok):
    tasks = [(key, prompt(tok, *args)) for r in rows for key, *args in examples(r)]
    for i in range(0, len(tasks), SIZE):
        yield tuple(zip(*tasks[i : i + SIZE], strict=True))


def run(folder, data, out):
    start = time.monotonic()
    torch.set_num_threads(14)
    parts = checked(data)
    validate(folder)
    opts = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(folder, padding_side="left", **opts)
    model = AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.bfloat16, use_safetensors=True, **opts
    ).eval()
    ids = [tok.encode(v, add_special_tokens=False) for v in ("no", "yes")]
    if ids != [[2152], [9693]]:
        raise ValueError("Check yes/no ids")
    head = model.lm_head.weight.detach()[[2152, 9693]]
    identity = {
        "files": {
            k: digest(HERE / k)
            for k in (
                "data.py",
                "witness.py",
                "encode.py",
                "cases.jsonl",
                "base.json",
                "PROTOCOL.md",
            )
        }
    }
    out.mkdir(exist_ok=True)
    meta = out / "run.json"
    if meta.exists():
        if json.loads(meta.read_bytes()) != identity:
            raise ValueError("Different study")
    else:
        if list(out.iterdir()):
            raise ValueError("Use a new folder")
        meta.write_text(json.dumps(identity, indent=2) + "\n")
    print(
        "Verified and loaded in",
        round(time.monotonic() - start, 2),
        "seconds",
        flush=True,
    )
    with torch.inference_mode():
        for split, rows in parts.items():
            dest = out / (split + ".safetensors")
            if dest.exists():
                print("Reusing", split, flush=True)
                continue
            before = time.monotonic()
            features = []
            lengths = []
            for i, (_, texts) in enumerate(batches(rows, tok)):
                inputs = batch(tok, list(texts))
                lengths.extend(inputs.attention_mask.sum(1).tolist())
                h = (
                    model.model(**inputs, use_cache=False)
                    .last_hidden_state[:, -1]
                    .clone()
                )
                if not torch.isfinite(h).all():
                    raise ValueError("Invalid state")
                features.append(h)
                if i % 16 == 0:
                    print(
                        split,
                        len(lengths),
                        len(rows) * 3,
                        round(time.monotonic() - before, 2),
                        flush=True,
                    )
            data = {
                "features": torch.cat(features),
                "head": head.contiguous(),
                "lengths": torch.tensor(lengths),
            }
            temp = dest.with_suffix(".tmp")
            save_file(data, temp, metadata={"study": digest(meta)})
            os.replace(temp, dest)
            print(
                split,
                len(lengths),
                sum(lengths),
                "tokens",
                round(time.monotonic() - before, 3),
                "s",
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "KiB",
                digest(dest),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.base, a.data, a.out)
