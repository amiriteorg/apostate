# SPDX-License-Identifier: AGPL-3.0-or-later
"""List, fetch or verify the exact public files used for local research."""

import argparse
import json
from pathlib import Path

from adapter import digest
from protocol import ROOT

PINS = json.loads((ROOT / "checkpoints.json").read_text())


def verify(folder, pin):
    expected = pin["files"]
    actual = {p.name for p in folder.iterdir() if p.name != ".cache"}
    if actual != set(expected):
        raise ValueError(
            "File list differs from the experiment. Choose a clean checkpoint folder."
        )
    for name, value in expected.items():
        path = folder / name
        if not path.is_file() or digest(path) != value:
            raise ValueError(f"{name} failed verification.")


def download(folder, pin, *, resume=False):
    """Fetch only pinned public files. The caller verifies them before use."""
    from huggingface_hub import snapshot_download

    folder.mkdir(parents=True, exist_ok=resume)
    snapshot_download(
        pin["repo"],
        revision=pin["revision"],
        local_dir=folder,
        allow_patterns=list(pin["files"]),
        token=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=PINS, nargs="?")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--fetch", type=Path, help="Download to a new folder and verify it"
    )
    action.add_argument("--verify", type=Path, help="Check a local folder offline")
    args = parser.parse_args()
    if not args.checkpoint and (args.fetch or args.verify):
        parser.error("Choose a checkpoint first")
    for key, pin in PINS.items():
        if args.checkpoint and key != args.checkpoint:
            continue
        print(
            key,
            pin["repo"],
            pin["revision"],
            f"{pin['bytes'] / 1e9:.2f} GB",
            flush=True,
        )
        if args.fetch:
            download(args.fetch, pin)
        if args.fetch or args.verify:
            verify(args.fetch or args.verify, pin)
            print("All checkpoint files verified.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as err:
        raise SystemExit(str(err))
