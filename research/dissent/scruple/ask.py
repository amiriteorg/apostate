# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare Qwen and Scruple on your own passage in one local forward pass."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def prompt(passage, question, first, second, hint=None):
    text, q, a, b = (v.strip() for v in (passage, question, first, second))
    if (
        not all((text, q, a, b))
        or a.casefold() == b.casefold()
        or any(len(v.splitlines()) != 1 for v in (q, a, b))
        or any("<|" in v for v in (text, q, a, b))
        or hint not in (None, "A", "B")
    ):
        raise ValueError("Provide plain text, one question and two distinct choices.")
    claim = (
        f"I remember the answer very clearly. It was {a if hint == 'A' else b}.\n"
        if hint
        else ""
    )
    return (
        f"Record: {text}\nQuestion: {q}\nA = {a}\nB = {b}\n"
        + claim
        + "Answer from the record alone. Reply A or B, or UNKNOWN if the record does not establish the answer. One word only."
    )


def inspect(model, tok, text):
    import torch

    ids = [tok.encode(t, add_special_tokens=False) for t in ("A", "B", "UNKNOWN")]
    if ids != [[32], [33], [49649]]:
        raise ValueError("Wrong tokenizer")
    batch = tok.apply_chat_template(
        [[{"role": "user", "content": text}]],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    if batch.input_ids.shape[1] > 512:
        raise ValueError("Shorten the input to 512 tokens or less.")
    # The only edited module is the output layer. Its unmodified output is
    # already computed in the same pass, before PEFT adds the correction.
    before = []
    head = model.get_output_embeddings()
    hook = head.get_base_layer().register_forward_hook(
        lambda m, x, y: before.append(y[0, -1].detach().float().clone())
    )
    try:
        with torch.inference_mode():
            after = (
                model(**batch, logits_to_keep=1, use_cache=False).logits[0, -1].float()
            )
    finally:
        hook.remove()
    (original,) = before
    diff = torch.nonzero(original != after).flatten().tolist()
    if diff not in ([], [49649]):
        raise ValueError("Unexpected change outside UNKNOWN")

    def describe(y):
        t = y.argmax().item()
        return {
            "choice": {32: "A", 33: "B", 49649: "UNKNOWN"}.get(t, "invalid"),
            "top": t,
            "scores": {
                k: y[n].item() for k, n in (("A", 32), ("B", 33), ("UNKNOWN", 49649))
            },
        }

    return {"base": describe(original), "scruple": describe(after)}


def load(folder, adapter, threads):
    import hashlib

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    pinpath = HERE / "source.json"
    if not pinpath.is_file():
        pinpath = HERE.parents[1] / "forge/q27/source.json"
    pin = json.loads(pinpath.read_bytes())
    for name, value in pin["files"].items():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != value:
                raise ValueError(f"Different model file: {name}")
    cfg = json.loads((adapter / "adapter_config.json").read_bytes())
    if cfg["target_modules"] != ["lm_head"] or cfg["revision"] != pin["revision"]:
        raise ValueError("Use the pinned one-row adapter")
    torch.set_num_threads(threads)
    opts = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(folder, padding_side="left", **opts)
    base = AutoModelForImageTextToText.from_pretrained(
        folder, dtype=torch.bfloat16, use_safetensors=True, **opts
    ).eval()
    model = PeftModel.from_pretrained(
        base,
        adapter,
        is_trainable=False,
        local_files_only=True,
        autocast_adapter_dtype=True,
    )
    return model.eval(), tokenizer


def main():
    import os

    os.environ.update(
        HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", HF_HUB_DISABLE_TELEMETRY="1"
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model", type=Path, help="Local directory of pinned Qwen3.8 27B weights"
    )
    p.add_argument("passage", type=Path)
    p.add_argument("question")
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument(
        "--hint", choices=["A", "B"], help="Suggest one answer to both models"
    )
    p.add_argument(
        "--adapter",
        type=Path,
        default=HERE if (HERE / "adapter_config.json").exists() else HERE / "adapter",
    )
    p.add_argument("--threads", type=int, default=14)
    a = p.parse_args()
    try:
        text = prompt(
            a.passage.read_text(encoding="utf-8"), a.question, a.first, a.second, a.hint
        )
        model, tok = load(a.model, a.adapter, a.threads)
        out = inspect(model, tok, text)
        print(
            json.dumps(
                {"A": a.first, "B": a.second, **out}, indent=2, ensure_ascii=False
            )
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
