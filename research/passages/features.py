# SPDX-License-Identifier: AGPL-3.0-or-later
"""Encode the frozen inputs once. Resume only from matching checkpoints."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from corpus import read

HERE = Path(__file__).resolve().parent
WIDTH = {"gemma": 768, "octen": 1024, "granite": 384}
LIMIT = {"gemma": 512, "octen": 32768, "granite": 8192}


def check(base, name):
    for line in (HERE / "hashes").read_text().splitlines():
        sha, path = line.split("  ")
        if path.startswith(name + "/"):
            with (base / Path(path).name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                    raise ValueError(f"Different encoder file {path}")


def encoder(base, name):
    check(base, name)
    os.environ.update(
        HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", HF_HUB_DISABLE_TELEMETRY="1"
    )
    from transformers import AutoModel, AutoTokenizer

    kw = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(base, **kw)
    tokenizer.padding_side = "left" if name == "octen" else "right"
    model = AutoModel.from_pretrained(base, dtype=torch.float32, **kw).eval()
    prompts = {"query": "", "document": ""}
    if name == "octen":
        prompts = json.loads((base / "config_sentence_transformers.json").read_bytes())[
            "prompts"
        ]
    if name == "gemma":
        prompts = {
            "query": "task: search result | query: ",
            "document": "title: none | text: ",
        }

    @torch.inference_mode()
    def apply(texts, query):
        prefix = prompts["query" if query else "document"]
        batch = tokenizer(
            [prefix + x for x in texts],
            padding=True,
            truncation=False,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        if batch.input_ids.shape[1] > LIMIT[name]:
            raise ValueError("Text too long. Split long paragraphs.")
        states = model(**batch).last_hidden_state
        if name == "gemma":
            pooled = (states * batch.attention_mask.unsqueeze(2)).sum(1)
        elif name == "octen":
            pooled = states[:, -1]
        else:
            pooled = states[:, 0]
        return F.normalize(pooled, dim=1)

    return apply


def digest(values):
    return hashlib.sha256(values.numpy().tobytes()).hexdigest()


def encode(apply, texts, name, query=False, cache=None):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = torch.empty(len(texts), WIDTH[name])
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(order), 512):
        ids = order[start : start + 512]
        group = [texts[i] for i in ids]
        if cache:
            path = cache / f"{start}.safetensors"
            key = hashlib.sha256(json.dumps([name, query, group]).encode()).hexdigest()
            if path.exists():
                with safe_open(path, framework="pt") as f:
                    part = f.get_tensor("rows")
                    if f.metadata() != {
                        "key": key,
                        "digest": digest(part),
                    } or part.shape != (len(ids), WIDTH[name]):
                        raise ValueError(f"Different or damaged block {path}")
                    vectors[ids] = part
                continue
        batch = max(1, min(32, 12000 // max(len(group[-1]), 1)))
        part = torch.cat(
            [apply(group[i : i + batch], query) for i in range(0, len(group), batch)]
        )
        if not torch.isfinite(part).all() or (part.norm(dim=1) - 1).abs().max() > 1e-4:
            raise ValueError("Invalid features.")
        vectors[ids] = part
        if cache:
            tmp = path.with_suffix(".partial")
            save_file(
                {"rows": part}, tmp, metadata={"key": key, "digest": digest(part)}
            )
            tmp.replace(path)
            print(
                name,
                cache.name,
                start + len(ids),
                len(texts),
                file=sys.stderr,
                flush=True,
            )
    return vectors


def signature(texts):
    return hashlib.sha256(json.dumps(texts, separators=(",", ":")).encode()).hexdigest()


def fields(name):
    return ["titles", "abstracts", "questions"] + (
        ["bodies"] if name == "granite" else []
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=WIDTH)
    p.add_argument("base", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    torch.set_num_threads(6)
    out = a.dest / (a.name + ".safetensors")
    if out.exists():
        p.error("Use a new feature file.")
    texts, _ = read(a.source)
    apply = encoder(a.base, a.name)
    vectors = {}
    for field in fields(a.name):
        vectors[field] = encode(
            apply,
            texts[field],
            a.name,
            field == "questions",
            a.dest / (a.name + "-" + field),
        )
    tmp = out.with_suffix(".partial")
    save_file(vectors, tmp, metadata={k: signature(texts[k]) for k in vectors})
    tmp.replace(out)
