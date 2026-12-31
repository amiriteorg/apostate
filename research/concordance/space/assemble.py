# SPDX-License-Identifier: AGPL-3.0-or-later
"""Assemble the small Docker build context from a complete Apostate checkout."""

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def assemble(dest):
    files = [
        HERE / name
        for name in (
            "app.py",
            "Dockerfile",
            "index.html",
            "README.md",
            "download.py",
            "requirements.txt",
            "revision.json",
        )
    ]
    files += [
        HERE.parent / name
        for name in (
            "archive.py",
            "capture.py",
            "economics.py",
            "embedding.json",
            "lookup.py",
            "policy.py",
            "search.py",
        )
    ]
    files.append(HERE.parents[1] / "forge/LICENSE")
    if not all(p.is_file() for p in files):
        raise ValueError("Use the complete Apostate source tree.")
    dest.mkdir()
    for path in files:
        shutil.copyfile(path, dest / path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    assemble(p.parse_args().out)
