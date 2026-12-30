# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fetch the original data or regenerate the frozen Granite vectors."""

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The small standalone download puts the shared scripts alongside this one.
if not (HERE / "corpus.py").is_file():
    sys.path.insert(1, str(HERE.parent / "passages"))

import corpus

URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
SHA = "2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93"


def fetch(path):
    if path.exists():
        raise FileExistsError(path)
    with (
        urllib.request.urlopen(URL, timeout=90) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        for member in archive:
            if (
                member.name == "qasper-dev-v0.3.json"
                and member.isfile()
                and member.size == 11398686
            ):
                raw = archive.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() == SHA:
                    with path.open("xb") as f:
                        f.write(raw)
                    return
    raise ValueError("Different QASPER development file.")


def read(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Use the pinned QASPER development file.")
    return corpus.unpack(json.loads(raw))


def key(text):
    return "".join(x for x in text.casefold() if x.isalnum())


def exclusions(questions, prior):
    old = {key(q) for q in prior}
    seen = set()
    out = []
    for q in questions:
        k = key(q)
        out.append("prior" if k in old else "repeat" if k in seen else None)
        seen.add(k)
    return out


def inputs(folder):
    text, labels = read(folder / "dev.json")
    old, before = corpus.read(folder / "test.json")
    if set(labels["papers"]) & set(before["papers"]):
        raise ValueError("Shared papers.")
    labels["excluded"] = exclusions(text["questions"], old["questions"])
    return text, labels


def encode(folder, base, dest):
    import torch
    from safetensors.torch import save_file

    import features

    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(7)
    apply = features.encoder(base, "granite")
    text, _ = read(folder / "dev.json")
    matrices = {}
    for name in ("questions", "bodies"):
        matrices[name] = features.encode(
            apply,
            text[name],
            "granite",
            name == "questions",
            dest.with_suffix(".chunks") / name,
        )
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
    for k in ("folder", "base", "out"):
        e.add_argument(k, type=Path)
    a = p.parse_args()
    if a.action == "fetch":
        a.folder.mkdir(parents=True, exist_ok=True)
        for name, loader in (("dev.json", fetch), ("test.json", corpus.fetch)):
            if not (a.folder / name).exists():
                loader(a.folder / name)
        _, labels = inputs(a.folder)
        print("Verified", len(labels["rows"]), "questions.")
    else:
        encode(a.folder, a.base, a.out)
