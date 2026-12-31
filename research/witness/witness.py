# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check a proposed answer against a passage with a local Witness checkpoint."""

import argparse
import json
from pathlib import Path

RULE = (
    "Does the document support the proposed answer to this exact question? "
    "Require the right relationship. A mention alone is insufficient."
)
MAX_LENGTH = 512


def prompt(tok, document, question, answer):
    for text in (document, question, answer):
        if not text.strip() or "<|" in text or len(text) > 8192:
            raise ValueError("Use short, nonempty plain text without template tokens")
    return tok.apply_chat_template(
        [
            {"role": "system", "content": RULE},
            {"role": "query", "content": question + "\nProposed answer: " + answer},
            {"role": "document", "content": document},
        ],
        tokenize=False,
    )


def batch(tok, texts):
    inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt")
    if inputs.input_ids.shape[1] > MAX_LENGTH:
        raise ValueError("Over 512 tokens. Supply a shorter passage.")
    return inputs


def load(folder, threads):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(threads)
    opts = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(folder, padding_side="left", **opts)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        folder,
        **opts,
        use_safetensors=True,
        dtype=torch.bfloat16,
        output_loading_info=True,
    )
    if model.config.id2label != {0: "UNSUPPORTED", 1: "SUPPORTED"} or any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError("Expected a complete Witness checkpoint")
    return model.eval(), tok


def predict(model, tok, texts):
    import torch

    with torch.inference_mode():
        logits = model(**batch(tok, texts), use_cache=False).logits.float()
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid scores")
    return (logits[:, 1] - logits[:, 0]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("document", type=Path, help="UTF-8 passage file")
    parser.add_argument("question")
    parser.add_argument("answer")
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    if a.threads < 1:
        parser.error("Use a positive thread count")
    model, tok = load(a.checkpoint, a.threads)
    text = prompt(tok, a.document.read_text(encoding="utf-8"), a.question, a.answer)
    (score,) = predict(model, tok, [text])
    print(
        json.dumps(
            {"prediction": model.config.id2label[int(score > 0)], "margin": score}
        )
    )


if __name__ == "__main__":
    main()
