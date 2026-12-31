# SPDX-License-Identifier: AGPL-3.0-or-later
"""Encode the public collections or your own text with a local, pinned Qwen encoder."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from records import HERE, digest, records

PIN = json.loads((HERE / "embedding.json").read_bytes())


def load(base, threads):
    os.environ.update(
        HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", TOKENIZERS_PARALLELISM="false"
    )
    import torch
    from transformers import AutoModel, AutoTokenizer

    for name, expected in PIN["files"].items():
        with (base / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Different encoder file {name}")
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(
        base, padding_side="left", local_files_only=True
    )
    model = AutoModel.from_pretrained(
        base, dtype=torch.float32, local_files_only=True, use_safetensors=True
    ).eval()
    prefix = json.loads((base / "config_sentence_transformers.json").read_bytes())[
        "prompts"
    ]["query"]

    def encode(texts, *, queries=False):
        if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("Provide nonempty strings.")
        parts = []
        with torch.inference_mode():
            for i in range(0, len(texts), 16):
                batch = tok(
                    [(prefix if queries else "") + t for t in texts[i : i + 16]],
                    padding=True,
                    return_tensors="pt",
                )
                if batch.input_ids.shape[1] > 512:
                    raise ValueError(
                        "Use passages of at most 512 tokens, including the query instruction."
                    )
                h = model(**batch, use_cache=False).last_hidden_state[:, -1]
                parts.append(torch.nn.functional.normalize(h.float(), dim=-1))
        return torch.cat(parts)

    return encode


def features(encoder, split):
    rows = records(split)
    q = encoder([r[lang] for lang in ("en", "zh") for r in rows], queries=True)
    d = encoder([r["text"] for r in rows])
    return {"questions": q, "records": d}


if __name__ == "__main__":
    from safetensors.torch import save_file

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("encoder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    args.out.mkdir()
    encoder = load(args.encoder, args.threads)
    for name in ("train", "dev", "test"):
        data = features(encoder, name)
        save_file(
            data,
            args.out / (name + ".safetensors"),
            metadata={"records": digest(records(name)), "encoder": PIN["revision"]},
        )
        print(name, len(data["questions"]), len(data["records"]), flush=True)
