# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the released encoder from an existing Qwen checkpoint and one changed matrix."""

import argparse
import json
import shutil
from pathlib import Path

from capture import PIN, TARGET, sha, validate

from archive import HERE, export


def restore(base, out):
    import torch
    from safetensors.torch import load_file, save_file

    if out.exists() or out.resolve().is_relative_to(base.resolve()):
        raise ValueError("Choose a new directory outside the base.")
    validate(base)
    release = json.loads((HERE / "training.json").read_bytes())
    original = load_file(base / "model.safetensors")
    patch = HERE / "down.safetensors"
    update = load_file(patch if patch.exists() else HERE / "update/down.safetensors")
    if (
        set(update) != {TARGET}
        or update[TARGET].shape != original[TARGET].shape
        or update[TARGET].dtype != torch.bfloat16
        or not torch.isfinite(update[TARGET]).all()
    ):
        raise ValueError("Check the projection update.")
    original.update(update)
    export(out)
    save_file(original, out / "model.safetensors", metadata={"format": "pt"})
    if sha(out / "model.safetensors") != release["sha256"]:
        raise ValueError("Output hash differs from the release.")
    for name in PIN["files"]:
        if name != "model.safetensors":
            shutil.copyfile(base / name, out / name)
    (out / "1_Pooling").mkdir()
    shutil.copyfile(HERE / "pooling.json", out / "1_Pooling/config.json")
    print("Verified", release["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    restore(a.base, a.out)
