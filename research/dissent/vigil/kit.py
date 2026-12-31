# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a deterministic zipapp. No network, checkpoint or third-party imports."""

import io
import json
import zipfile

import generate
import study


def build(raw):
    root = study.HERE
    local = (
        (root.parents[1] / "inquest/local.py")
        .read_text(encoding="utf-8")
        .replace("160 replies", "64 replies")
    )
    files = {
        "__main__.py": (root / "vigil.py").read_bytes(),
        "local.py": local.encode(),
        "weights.py": (root.parent / "scruple/weights.py").read_bytes(),
        "pins.json": json.dumps(generate.pin(), sort_keys=True).encode(),
        "run.jsonl": raw,
        "row.safetensors": (root / "adapter/row.safetensors").read_bytes(),
        "LICENSE": (root.parents[2] / "LICENSE").read_bytes(),
        "BASE-LICENSE": (root / "adapter/LICENSE").read_bytes(),
    }
    for k in (
        "pairs.jsonl",
        "study.py",
        "paths.py",
        "transfer.py",
        "replay.py",
        "PROTOCOL.md",
        "NOTICE.md",
    ):
        files[k] = (root / k).read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, value in sorted(files.items()):
            item = zipfile.ZipInfo(name)
            item.create_system = 3
            archive.writestr(item, value)
    return buf.getvalue()
