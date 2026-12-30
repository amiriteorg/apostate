# SPDX-License-Identifier: AGPL-3.0-or-later
"""Frozen text encoder from Paper-128. Load data and safetensors only, with no Hub code execution."""

import hashlib
import os
from pathlib import Path

import torch
import torch.nn.functional as F

DENSE = ("google/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e")


def check_base(folder, name):
    manifest = Path(__file__).with_name("base-hashes")
    for line in manifest.read_text().splitlines():
        expected, path = line.split("  ", 1)
        if path.rsplit("/", 1)[0] == name:
            with (folder / Path(path).name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(
                        f"Different encoder file {path}. Use the pinned revision."
                    )


def dense(folder):
    os.environ.update(
        HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", HF_HUB_DISABLE_TELEMETRY="1"
    )
    import transformers as t

    folder = Path(folder)
    check_base(folder, "gemma")
    tok = t.AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    model = t.AutoModel.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, dtype=torch.float32
    ).eval()

    @torch.inference_mode()
    def encode(texts, query):
        prefix = "task: search result | query: " if query else "title: none | text: "
        batch = tok(
            [prefix + x for x in texts],
            padding=True,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        if batch.input_ids.shape[1] > 512:
            raise ValueError(
                "Split long documents into shorter passages (512 tokens including the prefix)."
            )
        states = model(**batch).last_hidden_state
        return F.normalize((states * batch.attention_mask.unsqueeze(2)).sum(1), dim=1)

    return encode
