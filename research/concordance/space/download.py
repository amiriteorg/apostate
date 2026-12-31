# SPDX-License-Identifier: AGPL-3.0-or-later
"""Install the public archive at build time. The running app works offline."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download

revision = json.loads(Path("revision.json").read_bytes())["model"]
snapshot_download(
    "Apostate-Research/Apostate-Concordance-0.6B",
    revision=revision,
    token=False,
    local_dir="model",
    allow_patterns=[
        "model.safetensors",
        "index.safetensors",
        "config.json",
        "config_sentence_transformers.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "people.json",
        "notes.txt",
    ],
)
