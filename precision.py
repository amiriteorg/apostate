# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay four known switches and four matched prompts at two precisions."""

import argparse
import hashlib
from pathlib import Path

import alone
import alone_study
import checkpoints
import focused
from compute import Compute
from rerank import fingerprint

HERE = alone.HERE.parent / "precision"
FOCUS = [15, 16, 31, 32, 40, 42, 55, 56]
PINS = ("q4", "q8", "q14")
DTYPES = ("bfloat16", "float32")


def identity(pin, dtype, device):
    if (
        pin not in PINS
        or dtype not in DTYPES
        or device not in ("cpu", "cuda")
        or (device == "cuda" and (pin, dtype) != ("q4", "bfloat16"))
    ):
        raise ValueError("Expected the CPU matrix or the 4B laptop control.")
    source = hashlib.sha256()
    for name, value in sorted(checkpoints.PINS[pin]["files"].items()):
        source.update(name.encode() + b"\0" + bytes.fromhex(value))
    host = "gpu" if device == "cuda" else "cpu"
    expected = alone_study.expected(host)
    settings = {**expected["settings"], "dtype": dtype}
    if pin != "q4":
        del settings["chat_mode"]
        settings["enable_thinking"] = False
    pairs = alone_study.pairs()
    return {
        **expected,
        "model": source.hexdigest(),
        "format": focused.FORMAT,
        "adapter": expected["adapter"] if pin == "q4" else None,
        "test": fingerprint(pairs),
        "focus": FOCUS,
        "settings": settings,
        "groups": focused.select(alone.groups(len(pairs), 12), FOCUS),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pin", choices=PINS)
    p.add_argument("model", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=DTYPES, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue a matching local run from its saved batches",
    )
    args = p.parse_args()
    expected = identity(args.pin, args.dtype, args.device)
    if (args.pin == "q4") != (args.adapter is not None):
        p.error("Only the 4B replication requires the previous practice adapter.")
    alone.run(
        args.model,
        alone_study.pairs(),
        Compute(args.device, args.dtype, 12, 6),
        args.out,
        edit=args.adapter,
        instruction=alone.ASK,
        focus=FOCUS,
        resume=args.resume,
        expected=expected,
    )
