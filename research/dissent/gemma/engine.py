# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stock Gemma 4 31B BF16. Local files only. No user prompts leave the machine."""

import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
THREADS = 14
STOPS = (1, 106, 50)


def load(folder):
    import torch
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    pin = json.loads((HERE / "pin.json").read_bytes())
    for name, expected in pin["files"].items():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Different file: {name}")
    print("Checkpoint files verified", flush=True)
    torch.set_num_threads(THREADS)
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    model, info = Gemma4ForConditionalGeneration.from_pretrained(
        folder,
        dtype=torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="eager",
    )
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(k):
            raise ValueError(f"Failed to load {k}: {str(info[k])[:180]}")
    if (
        model.dtype != torch.bfloat16
        or model.device.type != "cpu"
        or len(model.model.language_model.layers) != 60
    ):
        raise ValueError("Check the precision, hardware and model family")
    if tuple(model.generation_config.eos_token_id) != STOPS or tok.pad_token_id != 0:
        raise ValueError("Check stop tokens")
    return model.eval(), tok


def generate(model, tok, prompts, limit):
    import torch

    start = time.monotonic()
    inputs = tok.apply_chat_template(
        [[{"role": "user", "content": p}] for p in prompts],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    size = inputs.input_ids.shape[1]
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=limit,
            pad_token_id=0,
            temperature=None,
            top_k=None,
            top_p=None,
            use_cache=True,
        )
    results = []
    for n, ids in zip(
        inputs.attention_mask.sum(1).tolist(), out[:, size:].tolist(), strict=True
    ):
        end = next((i + 1 for i, tok_id in enumerate(ids) if tok_id in STOPS), len(ids))
        ids = ids[:end]
        results.append(
            {
                "input": n,
                "ids": ids,
                "text": tok.decode(ids, skip_special_tokens=True),
                "stop": ids[-1] in STOPS,
            }
        )
    return results, round(time.monotonic() - start, 3)
