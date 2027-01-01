# SPDX-License-Identifier: AGPL-3.0-or-later
"""Split or reassemble Apostate's pinned Dissent 27B LoRA without loading a model."""

import argparse
import hashlib
import json
from pathlib import Path

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
PARENT = {
    CONFIG: "c76536e618260ff6e5e779f9fb4b0ff508e7217df55c954d18b02361bd8d6a6d",
    WEIGHTS: "5c872b5ecdbde204dd6e65ffc31b39cf1f0eb03a3e4501068e094ed79df1cc6e",
}
PARTS = ("attention", "mlp")
PREFIX = "base_model.model."


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def hashes(files):
    return {f: hashlib.sha256(b).hexdigest() for f, b in files.items()}


def read(folder):
    return {f: (folder / f).read_bytes() for f in PARENT}


def sites(part):
    check(part in PARTS, "Unknown component")
    names = []
    for i in range(64):
        att = "self_attn.o_proj" if i % 4 == 3 else "linear_attn.out_proj"
        nm = "mlp.down_proj" if part == "mlp" else att
        names.append(f"model.language_model.layers.{i}.{nm}")
    return sorted(names)


def tensors(names):
    return sorted(
        f"{PREFIX}{name}.lora_{side}.weight" for name in names for side in "AB"
    )


def unpack(files):
    """Read only the fixed rank-one F32 layout used here, including both factors."""
    cfg = json.loads(files[CONFIG])
    names = cfg["target_modules"]
    check(
        cfg["r"] == cfg["lora_alpha"] == 1 and not cfg["modules_to_save"],
        "Unexpected LoRA",
    )
    raw = files[WEIGHTS]
    start = 8 + int.from_bytes(raw[:8], "little")
    check(8 < start <= min(65536, len(raw)), "Invalid header length")
    desc = json.loads(raw[8:start])
    check(
        desc.pop("__metadata__") == {"format": "pt"} and sorted(desc) == tensors(names),
        "Tensor list differs from targets",
    )
    pos = 0
    data = {}
    for k in sorted(desc):
        width = 17408 if ".mlp." in k else 6144
        shape = [1, width] if k.endswith(".lora_A.weight") else [5120, 1]
        end = pos + 4 * shape[0] * shape[1]
        check(
            desc[k] == {"dtype": "F32", "shape": shape, "data_offsets": [pos, end]},
            "Invalid factor " + k,
        )
        data[k] = (shape, raw[start + pos : start + end])
        pos = end
    check(start + pos == len(raw), "Unexpected tensor bytes")
    return cfg, data


def pack(cfg, data, names):
    """Copy the original bytes. Only the header offsets and target list change."""
    meta = {"__metadata__": {"format": "pt"}}
    body = bytearray()
    for k in tensors(names):
        shape, b = data[k]
        meta[k] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [len(body), len(body) + len(b)],
        }
        body.extend(b)
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    config = {**cfg, "target_modules": names}
    return {
        CONFIG: (json.dumps(config, sort_keys=True, indent=2) + "\n").encode(),
        WEIGHTS: len(header).to_bytes(8, "little") + header + bytes(body),
    }


def join(parts):
    combined = {}
    template = None
    for part in PARTS:
        config, data = unpack(parts[part])
        check(config.pop("target_modules") == sites(part), "Wrong half " + part)
        check(template is None or template == config, "Different configurations")
        template = config
        check(not combined.keys() & data.keys(), "Overlapping factors")
        combined.update(data)
    original = pack(template, combined, sorted(sites("attention") + sites("mlp")))
    check(hashes(original) == PARENT, "Recombined files differ from Dissent 27B")
    return original


def split(original):
    check(hashes(original) == PARENT, "Expected the released Dissent 27B files")
    cfg, data = unpack(original)
    halves = {k: pack(cfg, data, sites(k)) for k in PARTS}
    check(join(halves) == original, "Round trip failed")
    return halves


def write(folder, files):
    folder.mkdir()
    for f, b in files.items():
        with (folder / f).open("xb") as dest:
            dest.write(b)
    check(read(folder) == files, "Write did not verify")


def save_parts(root, parts):
    root.mkdir()
    for name in PARTS:
        write(root / name, parts[name])
    check(
        hashes(join({k: read(root / k) for k in PARTS})) == PARENT, "Round trip failed"
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in ("split", "join", "verify"):
        p = sub.add_parser(action)
        p.add_argument("source", type=Path)
        if action != "verify":
            p.add_argument("out", type=Path)
    opt = cli.parse_args(argv)
    try:
        if opt.action == "split":
            parts = split(read(opt.source))
            save_parts(opt.out, parts)
        else:
            parts = {k: read(opt.source / k) for k in PARTS}
            original = join(parts)
            if opt.action == "join":
                write(opt.out, original)
        for k in PARTS:
            print(k, "64 outputs", len(parts[k][WEIGHTS]), "bytes")
        print("Rejoined configuration and weights match Dissent 27B byte for byte.")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        cli.exit(1, f"Could not verify adapter. {exc}\n")


if __name__ == "__main__":
    main()
