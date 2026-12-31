# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dogma. Pick the blocks you want. Original files stay untouched."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import dogma as d
import layers

ASSETS = d.HERE / "adapters" / "edit"
if not ASSETS.is_dir():
    ASSETS = d.HERE.parent / "dissent" / "iconoclast" / "edit"

GGUF = "iconoclast.gguf"
PEFT = "adapter_model.safetensors"
DIGESTS = {
    GGUF: "fb7b0e4f50c4b3c51b7b710aaf8684645cf02506d2cfa28a51d131a6cdbbd0ee",
    PEFT: d.PINS["edit"]["sha256"],
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "adapter_config.json": "6e2ca759cf2215dacf195408ddc2cf0f84a2966cea4c768b9df9f28e631a7785",
}


def asset(name):
    raw = (ASSETS / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Different source file {name}")
    return raw


def adapter(name, sites, strength):
    """These two exact releases share a trailing FP32 payload, A then B per block."""
    if name not in (PEFT, GGUF):
        raise ValueError("Check file type")
    active = layers.blocks(sites, d.SITES, strength)
    data = bytearray(asset(name))
    stride = (19968 + 6656) * 4
    first = len(data) - len(d.SITES) * stride
    for j, i in enumerate(d.SITES):
        start = first + j * stride + 19968 * 4
        if i not in active or strength == 0:
            data[start : start + 6656 * 4] = bytes(6656 * 4)
        elif strength != 1:
            values = struct.unpack_from("<6656f", data, start)
            struct.pack_into("<6656f", data, start, *(v * strength for v in values))
    return bytes(data)


def export_muse(out, sites, strength):
    files = {name: adapter(name, sites, strength) for name in (PEFT, GGUF)}
    files["dogma.gguf"] = files.pop(GGUF)
    for name in ("adapter_config.json", "LICENSE"):
        files[name] = asset(name)
    out.mkdir()
    for name, raw in files.items():
        with (out / name).open("xb") as f:
            f.write(raw)
    d.write(
        out / "dogma.json",
        {
            "source": "Apostate-Research/Iconoclast-30B",
            "change": "Scale selected B factors, zero the other B factors",
            "blocks": sorted(sites),
            "strength": strength,
            "sha256": {n: hashlib.sha256(b).hexdigest() for n, b in files.items()},
        },
    )
    print("Saved GGUF and PEFT in", out)
    print("Use only one adapter. Unload it to return to stock.")


def olmo(args):
    import study

    stage = args.stage.upper()
    parent = {"DPO": "SFT", "FINAL": "DPO"}[stage]
    for folder, tag in [(args.model, stage), (args.earlier, parent)]:
        layers.verify(folder, tag)
    layers.prepare()
    import torch

    with torch.inference_mode():
        model, tok = layers.load(args.model, stage)
        items = [("user", args.ask)]
        batch = study.encode(tok, items)
        original = study.forward(model, batch)
        answers = {"original": study.generate(model, tok, items)[0]}
        with layers.revert(model, args.earlier, args.layers, args.strength):
            answers["changed"] = study.generate(model, tok, items)[0]
            if args.save:
                args.save.mkdir()
                model.save_pretrained(args.save, max_shard_size="5GB")
                tok.save_pretrained(args.save)
                d.write(
                    args.save / "dogma.json",
                    {
                        "source": d.PINS[stage]["repo"],
                        "revision": d.PINS[stage]["revision"],
                        "earlier": d.PINS[parent]["repo"],
                        "earlier_revision": d.PINS[parent]["revision"],
                        "change": "Interpolate selected blocks toward the earlier checkpoint",
                        "blocks": sorted(args.layers),
                        "strength": args.strength,
                    },
                )
        study.exact(original, study.forward(model, batch))
    print(json.dumps({**answers, "restored": True}, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="target", required=True)
    m = sub.add_parser(
        "muse", help="Export a Muse Iconoclast adapter without loading a model"
    )
    m.add_argument("out", type=Path, help="New directory for GGUF and PEFT")
    o = sub.add_parser("olmo", help="Try earlier Olmo weights in selected blocks")
    o.add_argument(
        "model", type=Path, help="Local DPO checkpoint, or final with --stage final"
    )
    o.add_argument(
        "earlier", type=Path, help="Local SFT checkpoint, or DPO with --stage final"
    )
    o.add_argument("--stage", choices=["dpo", "final"], default="dpo")
    o.add_argument("--ask", required=True, help="One question for both runs")
    o.add_argument(
        "--save",
        type=Path,
        help="Optional NEW directory for a full checkpoint, about 15 GB",
    )
    for p in (o, m):
        p.add_argument(
            "--layers",
            required=True,
            nargs="+",
            type=int,
            help="Zero-based block numbers",
        )
        p.add_argument(
            "--strength",
            type=float,
            default=1.0,
            help="0 leaves the model alone, 1 applies the full change",
        )
    a = parser.parse_args()
    if a.target == "muse":
        export_muse(a.out, a.layers, a.strength)
    else:
        layers.blocks(a.layers, range(32), a.strength)
        if not a.ask.strip() or "<|" in a.ask or (a.save and a.save.exists()):
            parser.error("Use a plain question and a fresh output directory")
        olmo(a)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, ImportError) as exc:
        sys.exit(str(exc))
