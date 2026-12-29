# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make a small offline decoding table for the token IDs in a reply comparison."""

import argparse
from pathlib import Path

from rerank import read


def records(data):
    if isinstance(data, dict):
        if "ids" in data:
            yield data
        else:
            for value in data.values():
                yield from records(value)
    elif isinstance(data, list):
        for value in data:
            yield from records(value)


def make(tok, data):
    """Check every preview against the tokenizer, including partial UTF-8 characters."""
    pieces = {}
    inverse = None
    for row in records(data):
        prefix = bytearray()
        for n, i in enumerate(row["ids"], 1):
            if str(i) not in pieces:
                text = tok.decode([i], skip_special_tokens=True)
                if "\ufffd" in text:
                    # A single Qwen byte-level token may straddle a character boundary.
                    if inverse is None:
                        from transformers.convert_slow_tokenizer import bytes_to_unicode

                        inverse = {v: k for k, v in bytes_to_unicode().items()}
                    value = [inverse[c] for c in tok.convert_ids_to_tokens(i)]
                else:
                    value = list(text.encode())
                pieces[str(i)] = value
            prefix.extend(pieces[str(i)])
            if prefix.decode(errors="replace") != tok.decode(
                row["ids"][:n], skip_special_tokens=True
            ):
                raise ValueError(
                    f"Cannot reproduce a prefix ending with token {i}. Use a Qwen byte-level tokenizer."
                )
        if prefix.decode(errors="replace") != row["text"]:
            raise ValueError("Full reply changed during decoding.")
    return dict(sorted(pieces.items(), key=lambda item: int(item[0])))


def decode(pieces, ids):
    return bytes(b for i in ids for b in pieces[str(i)]).decode(errors="replace")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import os

    from compute import OFFLINE

    os.environ.update(OFFLINE)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    table = make(tok, [read(path) for path in a.runs])
    with a.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write("{\n" + ",\n".join(f'  "{k}": {v}' for k, v in table.items()) + "\n}\n")
    print(
        "Verified",
        len(table),
        "distinct tokens and every prefix against the local tokenizer.",
    )
