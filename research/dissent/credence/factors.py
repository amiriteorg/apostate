# SPDX-License-Identifier: AGPL-3.0-or-later
"""Package either site or both as an ordinary unmerged PEFT adapter."""

import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Scruple also has a fit.py. Only expose that directory while importing weights.
sys.path.insert(0, str(HERE.parent / "scruple"))
try:
    import weights
finally:
    sys.path.pop(0)

SITES = (60, 63)
SHAPES = {"A": (1, 17408), "B": (5120, 1)}
CONFIG = "adapter_config.json"
FILE = "adapter_model.safetensors"


def target(i):
    return f"model.language_model.layers.{i}.mlp.down_proj"


def pack(factors):
    if not factors or not set(factors) <= set(SITES):
        raise ValueError("Choose block 60, 63 or both")
    tensors = []
    for i, (a, b) in sorted(factors.items()):
        for letter, vals in (("A", a), ("B", b)):
            shape = SHAPES[letter]
            key = f"base_model.model.{target(i)}.lora_{letter}.weight"
            buf = struct.pack(f"<{shape[0] * shape[1]}f", *vals)
            tensors.append((key, "F32", list(shape), buf))
    cfg = {
        "base_model_name_or_path": weights.BASE,
        "revision": weights.REVISION,
        "task_type": "CAUSAL_LM",
        "bias": "none",
        "lora_alpha": 1,
        "inference_mode": True,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": 1,
        "target_modules": [target(i) for i in sorted(factors)],
    }
    return {CONFIG: weights.encode(cfg), FILE: weights.tensors(tensors)}
