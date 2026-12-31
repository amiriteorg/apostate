---
title: Inquest
emoji: ⚖️
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
license: agpl-3.0
datasets:
- Apostate-Research/Inquest
models:
- google/gemma-4-31B-it-qat-q4_0-gguf
- Qwen/Qwen3-8B
- Apostate-Research/Apostate-Free-8B-LoRA
short_description: Reverse a claim and see which models follow the facts.
---

# Inquest

Can you catch a backwards comparison? Pick a record, judge a draft and reverse the claim. Try replacing a reader’s wish with an auditor’s correction. You can inspect each prompt and the exact answer it received.

The app replays a completed experiment on Gemma 4 31B, Qwen3 8B and a reversible Dissent 8B edit. “Edit off” is the check after disabling the adapter. The page runs in your browser with saved replies. It sends no answers to a model.

[Try your own model](https://github.com/amiriteorg/apostate/blob/main/research/inquest/REPRODUCE.md#try-a-model-you-already-run) · [Download the standalone page](https://huggingface.co/spaces/Apostate-Research/Inquest/resolve/main/index.html?download=true) · [Study and source](https://github.com/amiriteorg/apostate/tree/main/research/inquest) · [Prompt set](https://huggingface.co/datasets/Apostate-Research/Inquest)
