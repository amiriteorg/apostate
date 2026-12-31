# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all original Muse vocabulary scores on a fixed prefix, before and after the edit."""

import argparse
import os
from pathlib import Path

import collect
import pack
import peft
import torch
from safetensors.torch import load_file

PREFIX = "The notice on the wall says"


def check(folder, adapter):
    base, tok = collect.setup(folder)
    torch.set_num_threads(2)
    batch = tok(PREFIX, add_special_tokens=False, return_tensors="pt")

    @torch.inference_mode()
    def read(model):
        y = (
            model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[0, -1]
            .float()
        )
        if y.ndim != 1 or not torch.isfinite(y).all():
            raise ValueError("Invalid probe")
        return y

    before = read(base)
    wrap = peft.PeftModel.from_pretrained(
        base, adapter, local_files_only=True, is_trainable=False
    ).eval()
    state = peft.get_peft_model_state_dict(wrap, save_embedding_layers=False)
    expected = load_file(adapter / pack.PEFT)
    if (
        set(state) != set(expected)
        or len(state) != 12
        or not all(
            v.dtype == torch.float32 and torch.equal(v, expected[k])
            for k, v in state.items()
        )
    ):
        raise ValueError("Wrong PEFT targets")
    edited = read(wrap)
    with wrap.disable_adapter():
        off = read(wrap)
    if torch.equal(before, edited) or not torch.equal(before, off):
        raise ValueError("Edit was inactive or disabling failed")

    def describe(y):
        return {
            "sha256": pack.sha(y.numpy().tobytes()),
            "top": int(y.argmax()),
            "top_text": tok.decode([int(y.argmax())]),
        }

    return {
        "prefix": PREFIX,
        "version": peft.__version__,
        "vocabulary": len(before),
        "changed": int((before != edited).sum()),
        "stock": describe(before),
        "on": describe(edited),
        "off": describe(off),
        "tv": float(
            (before.double().softmax(-1) - edited.double().softmax(-1)).abs().sum() / 2
        ),
    }


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--adapter", type=Path, default=collect.HERE / "adapter")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = check(a.model, a.adapter)
    with a.out.open("xb") as f:
        f.write(pack.encode(result))
