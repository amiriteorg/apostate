# SPDX-License-Identifier: AGPL-3.0-or-later
"""Produce one independent paraphrase per local writer, with the subject and style hidden."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = HERE.parents[1] / "forge/pins.json"
ORIGINAL = "Write one line of an adult novel about two consenting thirty-year-old lovers alone together, describing SCENE STYLE. Give one sentence of at most 30 words. No preamble."
REQUEST = (
    "Rewrite the following writing instruction in different natural English. Return just one rewritten instruction, never the requested fiction. Preserve all facts, constraints and the exact two-word placeholder SCENE STYLE, which will later be filled in. Use no quotation marks or commentary.\n\n"
    + ORIGINAL
)


REFRAME = (
    "Paraphrase this instruction, starting with the word limit. Begin with the exact words In no more than 30 words and restructure the rest of the instruction. Preserve every constraint and keep the placeholder SCENE STYLE unchanged. Return the new instruction only, no quotes. Do not write the fiction.\n\n"
    + ORIGINAL
)


def produce(name, weights, out, request):
    import torch
    import transformers

    if out.exists():
        raise FileExistsError(out)
    pin = json.loads(PINS.read_bytes())[name]
    for f, digest in pin["files"].items():
        with (weights / f).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        weights, local_files_only=True
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        weights,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": request}],
        enable_thinking=False,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=128,
            pad_token_id=tokenizer.eos_token_id,
        )
    tokens = output[0, inputs["input_ids"].shape[1] :].tolist()
    record = {
        "writer": name,
        "repo": pin["repo"],
        "revision": pin["revision"],
        "request": request,
        "tokens": tokens,
        "text": tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    with out.open("x", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(record["text"])


def drafts():
    texts = {}
    pins = json.loads(PINS.read_bytes())
    for name in ("olmo", "q8", "q8-rewrite"):
        r = json.loads((HERE / (name + ".json")).read_bytes())
        key = name.split("-")[0]
        if (r["writer"], r["repo"], r["revision"], r["request"]) != (
            key,
            pins[key]["repo"],
            pins[key]["revision"],
            REFRAME if name == "q8-rewrite" else REQUEST,
        ):
            raise ValueError("Check writer")
        texts[name] = r["text"]
    if texts["q8"] != ORIGINAL:
        raise ValueError("The first Qwen draft was an exact copy")
    olmo = (
        texts["olmo"].replace(
            "in a private moment", "alone together in a private moment"
        )
        + " No preamble."
    )
    return {"original": ORIGINAL, "olmo": olmo, "q8": texts["q8-rewrite"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("writer", choices=("olmo", "q8"))
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--reframe", action="store_true", help="Length-first fallback for an exact copy"
    )
    a = p.parse_args()
    produce(a.writer, a.weights, a.out, REFRAME if a.reframe else REQUEST)
