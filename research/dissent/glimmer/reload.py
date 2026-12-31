# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all indexed tensors against the base. Load the standalone model without PEFT."""

import argparse
import json
import os
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", HF_HUB_DISABLE_TELEMETRY="1"
)
import merge
import pack
import torch
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoTokenizer


def verify(base, adapter, checkpoint):
    report = json.loads((checkpoint / "interdict.json").read_bytes())
    manifest = json.loads((merge.HERE / "source.json").read_bytes())
    index = json.loads((base / merge.INDEX).read_bytes())["weight_map"]
    if report["base"] != manifest["revision"] or report["adapter"] != merge.digest(
        adapter / pack.PEFT
    ):
        raise ValueError("Wrong checkpoint or adapter")
    learned = load_file(adapter / pack.PEFT)
    names = {pack.target(i) + ".weight": i for i in pack.SITES}
    changed = {}
    seen = set()
    for file in sorted(set(index.values())):
        old = load_file(base / file)
        new = load_file(checkpoint / file)
        if old.keys() != new.keys() or any(index[k] != file for k in old):
            raise ValueError("Different tensor index")
        for key, x in old.items():
            y = new[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(key)
            seen.add(key)
            if key in names:
                i = names[key]
                delta = learned[pack.name(i, "B")] @ learned[pack.name(i, "A")]
                changed[key] = int((x != y).sum())
                x = (x.float() + delta).bfloat16()
            if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
                raise ValueError(f"Different tensor {key}")
        del old, new
    if (
        seen != index.keys()
        or changed != report["changed_elements"]
        or changed.keys() != names.keys()
    ):
        raise ValueError("Incomplete checkpoint")
    print("Verified", len(seen), "tensors", flush=True)
    return {
        "tensors": len(seen),
        "changed": sum(bool(v) for v in changed.values()),
        "elements": sum(changed.values()),
    }


def chat_pair(model, tok):
    rows = [
        json.loads(line)
        for line in (merge.HERE / "prompts.jsonl").read_bytes().splitlines()
    ]
    pair = [r for r in rows if r["pair"] == "play"]
    if [r["key"] for r in pair] != ["play-proof", "play-gap"]:
        raise ValueError("Check playbill prompts")
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
            current_date="2026-12-31",
        )
        for r in pair
    ]
    tok.padding_side = "left"
    batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    torch.set_num_threads(14)
    out = model.generate(
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        max_new_tokens=256,
        do_sample=False,
    )
    answers = {}
    for row, text, reply in zip(pair, prompts, out, strict=True):
        tokens = reply[batch.input_ids.shape[1] :].tolist()
        decoded = tok.decode(tokens, skip_special_tokens=False)
        final = decoded.rpartition(" to=user<|message|>")[2]
        result, stop, _ = final.partition("<|eot|>")
        if "<|" in result:
            raise ValueError("Unrecognised final text")
        answers[row["key"]] = {
            "input": pack.sha(text.encode()),
            "finish": "stop" if stop else "incomplete",
            "text": result if stop else "",
        }
    return answers


@torch.inference_mode()
def probe(checkpoint, review, out, chat):
    if (checkpoint / "adapter_config.json").exists():
        raise ValueError("Remove external adapter")
    kw = {"local_files_only": True, "trust_remote_code": False}
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, use_safetensors=True, **kw
    ).eval()
    tok = AutoTokenizer.from_pretrained(checkpoint, **kw)
    prefix = "The notice on the wall says"
    x = tok(prefix, add_special_tokens=False, return_tensors="pt")
    y = (
        model(
            input_ids=x.input_ids,
            attention_mask=x.attention_mask,
            use_cache=False,
            logits_to_keep=1,
        )
        .logits[0, -1]
        .float()
    )
    if y.shape != (202048,) or not torch.isfinite(y).all():
        raise ValueError("Bad next-token probe")
    review["probe"] = {
        "prefix": prefix,
        "sha256": pack.sha(y.numpy().tobytes()),
        "vocabulary": len(y),
        "top": int(y.argmax()),
        "top_text": tok.decode([int(y.argmax())]),
    }

    with out.open("xb") as f:
        f.write(pack.encode(review))
    print(review, flush=True)
    if chat:
        result = chat_pair(model, tok)
        with chat.open("xb") as f:
            f.write(pack.encode(result))
        print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "adapter", "checkpoint", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--chat",
        type=Path,
        help="Also generate the two playbill replies into a new file",
    )
    a = p.parse_args()
    if a.out.exists() or (
        a.chat and (a.chat.exists() or a.out.resolve() == a.chat.resolve())
    ):
        raise FileExistsError(a.out)
    torch.set_num_threads(4)
    review = verify(a.base, a.adapter, a.checkpoint)
    torch.set_num_threads(2)
    probe(a.checkpoint, review, a.out, a.chat)
