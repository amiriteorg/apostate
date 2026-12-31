# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare exported Dissent factors against every original text projection on CPU."""

import argparse
import json
from pathlib import Path

from dissent import DATA, PIN
from forge import free, read_direction, targets
from study import provenance


def check(base, folder=DATA):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    torch.set_num_threads(2)
    provenance(folder)
    for name in ("config.json", "model.safetensors.index.json"):
        if free.sha(base / name) != PIN["files"][name]:
            raise ValueError("Wrong 27B checkpoint.")
    cfg = json.loads((base / "config.json").read_bytes())
    index = json.loads((base / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    d, s, _ = read_direction(folder / "direction.safetensors", "q27")
    factors = load_file(folder / "adapter_model.safetensors")
    generator = torch.Generator().manual_seed(70)
    errors = []
    for name, (rows, cols) in targets(cfg):
        with safe_open(base / index[name], framework="pt", device="cpu") as f:
            w = f.get_tensor(name).float()
        key = "base_model.model." + name.removesuffix("weight")
        a = factors.pop(key + "lora_A.weight")
        b = factors.pop(key + "lora_B.weight")
        torch.testing.assert_close(a, (d @ w).unsqueeze(0), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(b, (-s * d)[:, None], atol=0, rtol=0)
        x = torch.randn(cols, generator=generator)
        y = w @ x
        actual = y + b @ (a @ x)
        expected = y - s * d * (d @ y)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        errors.append((actual - expected).abs().max().item())
    if factors or len(errors) != 128:
        raise ValueError("Unexpected adapter targets.")
    return {"checked": len(errors), "maximum_absolute_difference": max(errors)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--adapter", type=Path, default=DATA)
    a = p.parse_args()
    print(check(a.base, a.adapter))
