# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write identical FP32 factors for PEFT and llama.cpp. No tensor libraries required."""

import hashlib
import json
import struct
from pathlib import Path

SITES = (31, 35, 39, 43, 47, 51)
PEFT = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
GGUF = "interdict.gguf"
SHAPES = {"A": (1, 19968), "B": (6656, 1)}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(info):
    return (json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def target(i):
    return f"model.language_model.layers.{i}.mlp.down_proj"


def name(i, key):
    return f"base_model.model.{target(i)}.lora_{key}.weight"


def string(value):
    b = value.encode()
    return struct.pack("<Q", len(b)) + b


def padded(b, n):
    return b + bytes(-len(b) % n)


def bundle(parts, source):
    if set(parts) != {(i, key) for i in SITES for key in SHAPES}:
        raise ValueError("Expected both factors at all six language sites")
    config = {
        "base_model_name_or_path": source["repo"],
        "revision": source["revision"],
        "task_type": "CAUSAL_LM",
        "bias": "none",
        "lora_alpha": 1,
        "inference_mode": True,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": 1,
        "target_modules": [target(i) for i in SITES],
    }
    metadata = {
        "general.type": "adapter",
        "general.architecture": "muse-glimmer",
        "general.name": "Interdict 30B",
        "adapter.type": "lora",
        "adapter.lora.alpha": 1.0,
    }
    gg = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(parts), len(metadata)))
    for k, v in metadata.items():
        gg.extend(string(k))
        gg.extend(
            struct.pack("<I", 8) + string(v)
            if isinstance(v, str)
            else struct.pack("<If", 6, v)
        )
    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for (i, key), raw in sorted(parts.items()):
        rows, cols = SHAPES[key]
        start = len(payload)
        if len(raw) != 4 * rows * cols or start % 32:
            raise ValueError("Invalid factor dimensions")
        payload.extend(raw)
        header[name(i, key)] = {
            "dtype": "F32",
            "shape": [rows, cols],
            "data_offsets": [start, len(payload)],
        }
        gg.extend(string(f"blk.{i}.ffn_down.weight.lora_{key.lower()}"))
        gg.extend(struct.pack("<IQQIQ", 2, cols, rows, 0, start))
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    return {
        CONFIG: encode(config),
        PEFT: struct.pack("<Q", len(h)) + h + payload,
        GGUF: padded(bytes(gg), 32) + payload,
    }


def unpack(buf):
    size = struct.unpack_from("<Q", buf)[0]
    h = json.loads(buf[8 : 8 + size])
    parts = {}
    for i in SITES:
        for k, shape in SHAPES.items():
            entry = h[name(i, k)]
            start, end = entry["data_offsets"]
            if (
                entry["dtype"] != "F32"
                or tuple(entry["shape"]) != shape
                or not 0 <= start < end <= len(buf) - 8 - size
            ):
                raise ValueError("Invalid tensor")
            parts[i, k] = buf[8 + size + start : 8 + size + end]
    return parts


def write(folder, files):
    folder = Path(folder)
    folder.mkdir()
    for k, v in files.items():
        with (folder / k).open("xb") as f:
            f.write(v)
