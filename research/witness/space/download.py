# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fetch the published model at build time. The running service stays offline."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

pin = json.loads(Path("revision.json").read_bytes())
snapshot_download(
    "Apostate-Research/Witness-0.6B",
    revision=pin["revision"],
    local_dir="model",
    token=False,
    allow_patterns=list(pin["files"]),
)
for name, sha in pin["files"].items():
    with (Path("model") / name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected checkpoint file {name}")
