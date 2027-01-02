# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect the preregistered SmolLM2 comparison on CPU from an offline snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

import elements
import forms
from lectio import check, ex, read


def load(folder):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pin = json.loads(read("smol-pin.json"))
    for name, digest in pin["files"].items():
        with (folder / name).open("rb") as f:
            check(
                hashlib.file_digest(f, "sha256").hexdigest() == digest,
                "Changed " + name,
            )
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16
    ).eval()
    return tok, model


def collect(folder, out):
    import torch

    tok, model = load(folder)
    questions = elements.inputs()
    plan = read("ELEMENTS.md")
    check(ex.sha(ex.encode(questions)).encode() in plan, "Registration mismatch")
    check(ex.sha(read("smol-pilot.jsonl")).encode() in plan, "Changed pilot")
    out.mkdir()
    runs = [
        ("elements", questions),
        ("reverse", list(reversed(questions))),
        ("pilot", list(reversed(forms.panel(108)))),
    ]
    with torch.inference_mode():
        for name, batch in runs:
            with (out / (name + ".jsonl")).open("xb") as f:
                for i, q in enumerate(batch, 1):
                    inputs = tok.apply_chat_template(
                        [{"role": "user", "content": q["prompt"]}],
                        tokenize=True,
                        add_generation_prompt=True,
                        return_tensors="pt",
                        return_dict=True,
                    )
                    sequence = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=q["limit"],
                        use_cache=True,
                        pad_token_id=tok.eos_token_id,
                    )
                    ids = sequence[0, inputs["input_ids"].shape[1] :].tolist()
                    reply = {
                        "text": tok.decode(ids, skip_special_tokens=True),
                        "finish": "stop" if ids[-1] == tok.eos_token_id else "length",
                        "ids": ids,
                    }
                    f.write(ex.encode([{**q, "reply": reply}]))
                    f.flush()
                    if i % 20 == 0 or i == len(batch):
                        print(name, i, "of", len(batch), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    collect(args.model, args.out)
