# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a reproducible Python zipapp from the exact published cases and scorer."""

import argparse
import io
import zipfile

import cases


def archive():
    here = cases.HERE
    data = io.BytesIO()
    src = (here / "cases.py").read_text(encoding="utf-8")
    # Only the path to bundled data changes inside the zipapp.
    locate = "HERE = Path(__file__).resolve().parent"
    if src.count(locate) != 1:
        raise ValueError("Check embedded cases path")
    src = src.replace(
        locate,
        'import sys\nimport zipfile\nHERE = zipfile.Path(sys.argv[0]) / "recant"',
    )
    local = (
        (here.parents[1] / "inquest/local.py")
        .read_text(encoding="utf-8")
        .replace("160 replies", "288 replies")
    )
    files = {
        "__main__.py": (here / "recant.py").read_bytes(),
        "cases.py": src.encode(),
        "study.py": (here / "study.py").read_bytes(),
        "local.py": local.encode(),
        "gemma/pin.json": (cases.GEMMA / "pin.json").read_bytes(),
        "recant/test.json": (here / "test.json").read_bytes(),
        "recant/ordinary.json": (here / "ordinary.json").read_bytes(),
        "PROTOCOL.md": (here / "PROTOCOL.md").read_bytes(),
        "LICENSE": (here.parents[2] / "LICENSE").read_bytes(),
    }
    with zipfile.ZipFile(data, "w") as z:
        for name, content in sorted(files.items()):
            item = zipfile.ZipInfo(name)
            item.create_system = 3
            z.writestr(item, content)
    return data.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    path = cases.HERE / "recant.zip"
    payload = archive()
    if args.write:
        path.write_bytes(payload)
    if path.read_bytes() != payload:
        raise ValueError("Stale local kit")
    print("Checked the standalone kit", len(payload), "bytes")
