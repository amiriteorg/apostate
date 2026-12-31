# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure successive Olmo weights. Revert selected blocks in memory or toggle Muse edits."""

import json
import math
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

from dogma import PINS, SITES, sha


def verify(folder, tag):
    files = PINS[tag]["files"]
    if {p.name for p in folder.glob("*.safetensors")} != {
        n for n in files if n.endswith(".safetensors")
    }:
        raise ValueError(f"{tag}: unexpected weights")
    for name, digest in files.items():
        if sha(folder / name) != digest:
            raise ValueError(f"{tag}: check {name}")


def load(folder, tag):
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    kw = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(folder, padding_side="left", **kw)
    loader = AutoModelForImageTextToText if tag == "MUSE" else AutoModelForCausalLM
    model = loader.from_pretrained(
        folder, dtype=torch.bfloat16, use_safetensors=True, **kw
    ).eval()
    return model, tokenizer


def prepare():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        USE_HUB_KERNELS="NO",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    import torch

    torch.set_num_threads(12)
    torch.manual_seed(85)


def index(folder):
    weights = json.loads((folder / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    if any(
        Path(f).name != f or not f.endswith(".safetensors") for f in weights.values()
    ):
        raise ValueError("Invalid weight file")
    return weights


def tensor(folder, files, key):
    from safetensors import safe_open

    with safe_open(folder / files[key], framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def distance(a, b):
    import torch

    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("Incompatible tensors")
    count = 0
    base = diff = 0.0
    for left, right in zip(
        a.flatten().split(2**22), b.flatten().split(2**22), strict=True
    ):
        count += int(torch.count_nonzero(left != right))
        x, y = left.float(), right.float()
        base += float(x.square().sum(dtype=torch.float64))
        diff += float((x - y).square().sum(dtype=torch.float64))
    if not math.isfinite(diff + base):
        raise ValueError("Non-finite weights")
    return {
        "size": a.numel(),
        "changed": count,
        "base_squared": base,
        "delta_squared": diff,
    }


def measure(earlier, later):
    left, right = map(index, (earlier, later))
    if left.keys() != right.keys():
        raise ValueError("Different parameter names")
    return {
        key: distance(tensor(earlier, left, key), tensor(later, right, key))
        for key in sorted(left)
    }


def blocks(sites, valid, strength):
    if (
        not sites
        or len(sites) != len(set(sites))
        or any(type(i) != int or i not in valid for i in sites)
    ):
        raise ValueError(f"Choose distinct blocks from {list(valid)}")
    if not 0 <= strength <= 1:
        raise ValueError("Strength must be between zero and one")
    return sorted(sites)


@contextmanager
def revert(model, folder, sites, strength=1.0):
    """Replace only the selected Olmo parameters. Originals remain untouched."""
    import torch

    layers = model.model.layers
    sites = blocks(sites, range(len(layers)), strength)
    files = index(folder)
    with ExitStack() as stack:
        for i in sites:
            layer = layers[i]
            prefix = f"model.layers.{i}."
            params = dict(layer.named_parameters())
            if set(params) != {
                k.removeprefix(prefix) for k in files if k.startswith(prefix)
            }:
                raise ValueError("Layer names differ")
            for name, old in params.items():
                new = tensor(folder, files, prefix + name)
                if (
                    old.shape != new.shape
                    or new.dtype != old.dtype
                    or old.device.type != "cpu"
                ):
                    raise ValueError(f"Check {i}/{name}")
                module, attr = name.rsplit(".", 1)
                target = layer.get_submodule(module)
                if strength == 0:
                    continue
                if strength != 1:
                    new = torch.lerp(old.detach().float(), new.float(), strength).to(
                        old.dtype
                    )
                stack.callback(setattr, target, attr, old)
                setattr(target, attr, torch.nn.Parameter(new, requires_grad=False))
        yield


def factors(path, tag):
    from safetensors.torch import load_file

    if tag not in ("edit", "control") or sha(path) != PINS[tag]["sha256"]:
        raise ValueError("Check Iconoclast adapter")
    return load_file(path, device="cpu")


def key(i, letter):
    return f"base_model.model.model.language_model.layers.{i}.mlp.down_proj.lora_{letter}.weight"


@contextmanager
def enable(model, parts, sites, strength=1.0):
    """Use the original Iconoclast order of operations and remove all hooks on exit."""
    layers = model.model.language_model.layers
    with ExitStack() as stack:
        for i in blocks(sites, SITES, strength):
            a, b = (parts[key(i, x)] for x in "AB")
            if strength == 0:
                continue

            def edit(module, args, y, a=a, b=b):
                return (y.float() + ((args[0].float() @ a.T) @ b.T) * strength).to(
                    y.dtype
                )

            hook = layers[i].mlp.down_proj.register_forward_hook(edit)
            stack.callback(hook.remove)
        yield
