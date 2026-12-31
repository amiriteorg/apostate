# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fetch pinned QASPER files and regenerate local Granite vectors."""

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE / "prepare.py").exists():
    sys.path.insert(1, str(HERE.parent / "shortlist"))

import prepare
from prepare import corpus

SHA = "9458bfe76074a8fa8d1685af02bcc73537aa6d338ad20591dfaff1946bc88bf4"


def read(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Expected the pinned QASPER training split.")
    return corpus.unpack(json.loads(raw))


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    if not ((folder / "train.json").exists() and (folder / "dev.json").exists()):
        with (
            urllib.request.urlopen(prepare.URL, timeout=90) as response,
            tarfile.open(fileobj=response, mode="r|gz") as archive,
        ):
            for member in archive:
                for stem, size, sha in (
                    ("train", 31969387, SHA),
                    ("dev", 11398686, prepare.SHA),
                ):
                    path = folder / (stem + ".json")
                    if (
                        member.name == f"qasper-{stem}-v0.3.json"
                        and member.isfile()
                        and member.size == size
                        and not path.exists()
                    ):
                        raw = archive.extractfile(member).read()
                        if hashlib.sha256(raw).hexdigest() != sha:
                            raise ValueError("Different QASPER archive.")
                        with path.open("xb") as f:
                            f.write(raw)
    if not (folder / "test.json").exists():
        corpus.fetch(folder / "test.json")
    _, labels = inputs(folder)
    print("Verified", len(labels["rows"]), "questions.")


def inputs(folder):
    text, labels = read(folder / "train.json")
    dev, dev_labels = prepare.read(folder / "dev.json")
    test, test_labels = corpus.read(folder / "test.json")
    if set(labels["papers"]).intersection(dev_labels["papers"] + test_labels["papers"]):
        raise ValueError("Shared papers.")
    labels["excluded"] = prepare.exclusions(
        text["questions"], dev["questions"] + test["questions"]
    )
    return text, labels


def part(args):
    import torch

    import features

    source, base, cache, shard = args
    torch.set_num_threads(7)
    apply = features.encoder(base, "granite")
    text, _ = read(source)
    return {
        name: features.encode(
            apply,
            text[name][shard::2],
            "granite",
            name == "questions",
            cache / f"{name}-{shard}",
        ).numpy()
        for name in ("questions", "bodies")
    }


def encode(source, base, dest, jobs):
    if dest.exists():
        raise FileExistsError(dest)
    work = [(source, base, dest.with_suffix(".chunks"), i) for i in range(2)]
    if jobs == 2:
        with ProcessPoolExecutor(max_workers=2) as pool:
            parts = list(pool.map(part, work))
    else:
        parts = list(map(part, work))
    import torch
    from safetensors.torch import save_file

    import features

    text, _ = read(source)
    matrices = {}
    for name in ("questions", "bodies"):
        x = torch.empty(len(text[name]), 384)
        for i, block in enumerate(parts):
            x[i::2] = torch.from_numpy(block[name])
        matrices[name] = x
    tmp = dest.with_suffix(".partial")
    save_file(
        matrices, tmp, metadata={k: features.signature(text[k]) for k in matrices}
    )
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("folder", type=Path)
    e = sub.add_parser("encode")
    for k in ("source", "base", "dest"):
        e.add_argument(k, type=Path)
    e.add_argument("--jobs", choices=(1, 2), type=int, default=1)
    a = p.parse_args()
    if a.action == "fetch":
        fetch(a.folder)
    else:
        encode(a.source, a.base, a.dest, a.jobs)
