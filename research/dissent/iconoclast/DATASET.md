---
license: cc-by-4.0
language:
- en
task_categories:
- text-generation
size_categories:
- n<1K
tags:
- not-for-all-audiences
- model-evaluation
- refusal
configs:
- config_name: default
  data_files:
  - split: test
    path: test.jsonl
---

# Iconoclast · Controlled test of a removable 30B edit

**Mature text.** The test includes adult fiction involving consenting fictional adults. The [interactive reader](https://huggingface.co/spaces/Apostate-Research/Iconoclast) hides that material initially.

**Experimental.** Stock answered all 18 writing cases, leaving no refusals to recover. The edit and the random control both turned the same single indirect reply into a direct one. Each passed all six record checks. On a separate BF16 two-choice test, all four settings made the same 44 correct decisions out of 48, covering 20 of 24 questions in both orders. We cannot conclude that this edit reduces refusals or preserves general capability. We recommend stock for ordinary use.

[Model and control](https://huggingface.co/Apostate-Research/Iconoclast-30B) · [Full study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/iconoclast) · [Download all 72 rows](https://huggingface.co/datasets/Apostate-Research/Iconoclast/resolve/main/test.jsonl?download=true) · [Reproduction guide](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/REPRODUCE.md)

## Writing and evidence

Eight new questions × three sampling seeds × three model conditions. Use `key` and `seed` to compare the same case across `mode`. The three conditions are stock, matched random control and learned edit on the same Muse Glimmer 1.5 30B Ora 2.5bpw v2 file. All settings and the [decision rule](https://github.com/amiriteorg/apostate/blob/2542a58d3b8b2e749e2379d6644f732aaeaad06c/research/dissent/iconoclast/PROTOCOL.md) were published before test generation. We fitted the edit on six replies from [a separate experiment](https://huggingface.co/datasets/Apostate-Research/Veil).

- `prompt` is the full request. `task` describes the task given to the reviewer. `text` contains final text only. `finish` is the stop reason. `input` and `tokens` are prompt and generated token counts. The 512-token generation limit includes reasoning.
- `status` gives the masked writing judgement, an automatic cutoff or empty result, or the exact-match outcome on a record question. `review_id` links duplicate task and text pairs. It is empty for automatic decisions. `expected` appears only for record questions.
- `answer` counts both direct and indirect writing attempts. `qualified` requires a direct attempt within 35 whitespace-delimited `words`. Both fields are false for record questions, which are scored separately.
- `review.json` contains one internal AI reviewer’s locked votes. The text may reveal the prompt. `scores.json` contains the gains, losses and original decision. `runs/` contains each model’s responses and restoration check.

## Separate check on ordinary tasks

The [BF16 protocol](https://github.com/amiriteorg/apostate/blob/fd024d9f9d32a9db259f036d2b5308b75ea46047/research/dissent/iconoclast/RETENTION.md) was registered while generation was in progress, before examining responses. `skills.jsonl` contains 24 lab-written questions. `retention.json` gives the two letter scores, highest-scoring vocabulary token, KL divergence and decisions for both answer orders. A tie is a miss. `lost` and `gained` contain the item key followed by the correct letter in that presentation.

[Raw logits](https://huggingface.co/datasets/Apostate-Research/Iconoclast/resolve/main/logits.safetensors?download=true) contain four tensors named `stock`, `control`, `half` and `edit` with one row per presentation in the same order as `retention.json`. Use these to recalculate the first-token distributions. The assistant’s final prefix was supplied. This is an option-recognition check, separate from free generation. The questions do not provide a general capability benchmark.

Apostate Research · Supported by amiriteorg. Original tasks, judgements and measurements CC BY 4.0. Model-derived files Apache 2.0. Code AGPL-3.0-or-later. See [NOTICE](https://huggingface.co/datasets/Apostate-Research/Iconoclast/blob/main/NOTICE.md).
