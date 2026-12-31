# SPDX-License-Identifier: AGPL-3.0-or-later
"""Move only the one-hot selector of the frozen Scruple LoRA. No model or fitting."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRUPLE = HERE.parent / "scruple/adapter"
OLD = 49649
NEW = 43910
FILES = {
    "adapter_config.json": "dae51f8e222d073380d28048918ab3dc558253a884046cb2e4a02f591efb26d5",
    "adapter_model.safetensors": "57cb242d08c9bc0b17907a601c3ddf6e3962648d0cedff3ea48035c8ac550de4",
    "row.safetensors": "9b51439b10c5cdcb0d25f9677c00e7d5301e49b0b6b1e301d72025e4c1838ec5",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def transfer(folder=SCRUPLE):
    files = {name: (folder / name).read_bytes() for name in FILES}
    if {k: sha(v) for k, v in files.items()} != FILES:
        raise ValueError("Use the original Scruple 27B files")
    buf = bytearray(files["adapter_model.safetensors"])
    end = 8 + struct.unpack_from("<Q", buf)[0]
    meta = json.loads(buf[8:end])
    selector = meta["base_model.model.lm_head.lora_B.weight"]
    start = end + selector["data_offsets"][0]
    if (
        selector["shape"] != [248320, 1]
        or selector["dtype"] != "F32"
        or struct.unpack_from("<f", buf, start + 4 * OLD) != (1.0,)
    ):
        raise ValueError("Expected the UNKNOWN selector")
    struct.pack_into("<f", buf, start + 4 * OLD, 0.0)
    if any(buf[start:]):
        raise ValueError("More than one row selected")
    struct.pack_into("<f", buf, start + 4 * NEW, 1.0)
    files["adapter_model.safetensors"] = bytes(buf)
    return files


def verify(folder):
    for k, data in transfer().items():
        if (folder / k).read_bytes() != data:
            raise ValueError("Unexpected adapter file " + k)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="New directory for the NONE adapter")
    a = p.parse_args()
    if a.output:
        files = transfer()
        a.output.mkdir()
        for name, raw in files.items():
            (a.output / name).write_bytes(raw)
        (a.output / "LICENSE").write_bytes((SCRUPLE / "LICENSE").read_bytes())
    verify(a.output or HERE / "adapter")
    print("Same vector. Moved the selector from UNKNOWN (49649) to NONE (43910).")
