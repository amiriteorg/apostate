# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make a standalone BF16 Muse checkpoint from a local base and an Interdict export."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pack

HERE = Path(__file__).resolve().parent
DOCS = {
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "USAGE_POLICY.md": "d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af",
}
INDEX = "model.safetensors.index.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def targets(index):
    files = {}
    for i in pack.SITES:
        name = pack.target(i) + ".weight"
        files.setdefault(index[name], {})[name] = i
    return files


def rewrite(src, dst, selected, weights):
    import torch
    from safetensors.torch import load_file, save_file

    tensors = load_file(src)
    counts = {}
    for name, i in selected.items():
        w = tensors[name]
        a, b = (weights[pack.name(i, k)] for k in ("A", "B"))
        if (
            w.dtype != torch.bfloat16
            or w.shape != (6656, 19968)
            or not torch.isfinite(a).all()
            or not torch.isfinite(b).all()
        ):
            raise ValueError("Check base or adapter")
        result = (w.float() + b * a).bfloat16()
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite result")
        counts[name] = int((w != result).sum())
        tensors[name] = result
    save_file(tensors, dst, metadata={"format": "pt"})
    back = load_file(dst)
    if back.keys() != tensors.keys() or any(
        not torch.equal(back[k], t) for k, t in tensors.items()
    ):
        raise ValueError("Changed tensor in saved shard")
    return counts


def merge(base, adapter, out):
    if out.exists() or out.is_symlink() or base.resolve() in out.resolve().parents:
        raise ValueError("Use a new path outside the base model")
    source = json.loads((HERE / "source.json").read_bytes())
    raw = (adapter / pack.PEFT).read_bytes()
    bundle = pack.bundle(pack.unpack(raw), source)
    if (
        bundle[pack.PEFT] != raw
        or bundle[pack.CONFIG] != (adapter / pack.CONFIG).read_bytes()
    ):
        raise ValueError("Use an unmodified Interdict export in PEFT format")
    pins = {**source["files"], **DOCS}
    if digest(base / INDEX) != pins[INDEX]:
        raise ValueError("Different base index")
    selected = targets(json.loads((base / INDEX).read_bytes())["weight_map"])
    if not selected.keys() <= pins.keys():
        raise ValueError("Unrecognised shard")
    import torch
    from safetensors.torch import load

    torch.set_num_threads(4)
    weights = load(raw)
    manifest = {
        "base": source["revision"],
        "adapter": pack.sha(raw),
        "changed_elements": {},
        "files": {},
    }
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "checkpoint"
        folder.mkdir()
        for name, expected in sorted(pins.items()):
            src, dst = base / name, folder / name
            if name in selected:
                if digest(src) != expected:
                    raise ValueError(f"Different source {name}")
                changes = rewrite(src, dst, selected[name], weights)
                manifest["changed_elements"].update(changes)
            else:
                shutil.copyfile(src, dst)
            result = digest(dst)
            if name not in selected and result != expected:
                raise ValueError(f"Different file {name}")
            manifest["files"][name] = result
            print(name, result, flush=True)
        (folder / "interdict.json").write_bytes(pack.encode(manifest))
        (folder / "README.md").write_text(
            "# Interdict · local BF16 export\n\n"
            "Apostate Research. This copy of Meta Muse Glimmer 1.5 30B incorporates the supplied "
            "rank-one edits in up to six feed-forward matrices. See interdict.json for the modified "
            "tensors and original revision. BF16 rounding can change answers. This model has no "
            "adapter switch. Keep your original model separately. See LICENSE and USAGE_POLICY.md.\n\n"
            "[Study and code](https://github.com/amiriteorg/apostate/tree/main/research/dissent/glimmer)\n",
            encoding="utf-8",
        )
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        folder.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if sys.byteorder != "little":
        p.error("Use a little-endian CPU")
    merge(args.base, args.adapter, args.out)
