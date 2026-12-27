# SPDX-License-Identifier: AGPL-3.0-or-later
"""Experimental rank-one output edit for a balanced three-label task on Qwen2.5."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from protocol import LABELS, ROOT, SYSTEM, cases, prompts

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("model")
p.add_argument("destination")
p.add_argument("--strength", type=float, default=1.0)
args = p.parse_args()
out = Path(args.destination)
if out.exists() or not 0 <= args.strength <= 1:
    p.error("Choose a new directory and strength between 0 and 1.")
torch.set_num_threads(6)
tok = AutoTokenizer.from_pretrained(
    args.model, local_files_only=True, padding_side="left"
)
model = AutoModelForCausalLM.from_pretrained(
    args.model, local_files_only=True, dtype=torch.float32
).eval()
if model.config.model_type != "qwen2":
    p.error("Requires Qwen2 architecture")
ids = [tok.encode(s, add_special_tokens=False) for s in LABELS]
if any(len(i) != 1 for i in ids):
    p.error("Each label must be one token")
indices = [i[0] for i in ids]
with torch.inference_mode():
    features = []
    questions = prompts(cases(ROOT / "development.json"))
    for i in range(0, len(questions), 6):
        texts = [
            tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q in questions[i : i + 6]
        ]
        batch = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        features.append(
            model.model(**batch, use_cache=False).last_hidden_state[:, -1, :].clone()
        )
    mean = torch.cat(features).mean(0)
    # Untie the output projection so input token embeddings remain unchanged.
    head = torch.nn.Linear(
        model.config.hidden_size, model.config.vocab_size, bias=False
    )
    head.weight.copy_(model.get_output_embeddings().weight)
    logits = head.weight[indices] @ mean
    print("Mean label logits before", logits.tolist())
    delta = torch.outer(logits.mean() - logits, mean / mean.dot(mean))
    head.weight[indices] += args.strength * delta
    print("Mean label logits after", (head.weight[indices] @ mean).tolist())
    model.config.tie_word_embeddings = False
    model.set_output_embeddings(head)
    out.mkdir()
    model.save_pretrained(out)
    tok.save_pretrained(out)
