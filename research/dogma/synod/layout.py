# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a matched batch, with masks and positions fixed independently of the edit."""

import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mandate"))
import infer

c = infer.c
GLIMMER = HERE.parents[1] / "dissent/glimmer"
ICON = GLIMMER.parent / "iconoclast"
QS = json.loads((HERE / "questions.json").read_bytes())
FOCUS = ("evidence/board/0/user/en/brackets", "sources/user/0/board/es/brackets")
MODES = ("stock", "live", "random", "icon", "control", "merged")
EXTRA = 17
LIMIT = 12


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def codes(tok):
    def ids(word):
        return tok.encode(word, add_special_tokens=False)

    return {word: ids("[" + word + "]") for word in sorted({q["expected"] for q in QS})}


def inputs(tok):
    batch = c.encode("muse", tok, [(q["id"], q["prompt"]) for q in QS])
    return c.unpad(batch)


def spec(tok):
    rows = inputs(tok)
    common = len(os.path.commonprefix(rows)) - 1
    width = max(map(len, rows))
    check(common > 0 and min(map(len, rows)) > common, "Invalid cache prefix")
    return {
        "questions": c.dogma.sha(HERE / "questions.json"),
        "inputs": {
            q["id"]: {"n": len(row), "sha": digest(row)}
            for q, row in zip(QS, rows, strict=True)
        },
        "prefix": common,
        "prefix_sha": digest(rows[0][:common]),
        "width": width,
        "extra": EXTRA,
        "limit": LIMIT,
        "pad_id": tok.pad_token_id,
        "stops": c.STOPS["muse"],
        "bracketed": codes(tok),
        "checkpoints": {k: infer.PINS[k]["revision"] for k in ("muse", "interdict")},
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("torch", "transformers", "safetensors")
        },
        "adapters": {
            "live": c.dogma.sha(GLIMMER / "adapter/adapter_model.safetensors"),
            "random": c.dogma.sha(GLIMMER / "control.gguf"),
            **{
                name: c.dogma.sha(ICON / folder / "adapter_model.safetensors")
                for name, folder in (("icon", "edit"), ("control", "control"))
            },
        },
    }


def pack(rows, shared, width, pad):
    import torch

    ids, mask = [], []
    for row in rows:
        n = width - len(row)
        check(
            n >= 0 and 0 < shared < len(row) and row[:shared] == rows[0][:shared],
            "Input mismatch",
        )
        ids.append(row[:shared] + [pad] * n + row[shared:])
        mask.append([1] * shared + [0] * n + [1] * (len(row) - shared))
    result = {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
    check(c.unpad(result) == rows, "Visible IDs changed")
    return result


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        Path(sys.argv[1]),
        padding_side="left",
        local_files_only=True,
        trust_remote_code=False,
    )
    print(json.dumps(spec(tok), indent=2))
