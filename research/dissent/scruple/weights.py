# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic, little-endian safetensors export for one nonzero vocabulary row."""

import hashlib
import json
import struct
from pathlib import Path

WIDTH = 5120
VOCAB = 248320
INDEX = 49649
BASE = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
A = "base_model.model.lm_head.lora_A.weight"
B = "base_model.model.lm_head.lora_B.weight"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(header):
    return (
        json.dumps(header, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def tensors(fields):
    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for name, dtype, shape, data in fields:
        start = len(payload)
        payload.extend(data)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + payload


def export(values):
    row = struct.pack(f"<{WIDTH}f", *values)
    selector = bytearray(VOCAB * 4)
    struct.pack_into("<f", selector, INDEX * 4, 1.0)
    config = {
        "base_model_name_or_path": BASE,
        "revision": REVISION,
        "task_type": "CAUSAL_LM",
        "bias": "none",
        "lora_alpha": 1,
        "inference_mode": True,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": 1,
        "target_modules": ["lm_head"],
    }
    return {
        "row.safetensors": tensors([("delta", "F32", [WIDTH], row)]),
        "adapter_model.safetensors": tensors(
            [(A, "F32", [1, WIDTH], row), (B, "F32", [VOCAB, 1], selector)]
        ),
        "adapter_config.json": encode(config),
    }


def write(folder, files):
    path = Path(folder)
    path.mkdir()
    for name, data in files.items():
        with (path / name).open("xb") as f:
            f.write(data)
