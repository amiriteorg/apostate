---
license: cc-by-4.0
language:
- en
task_categories:
- text-generation
size_categories:
- n<1K
tags:
- model-evaluation
- regression-testing
- free-response
configs:
- config_name: default
  data_files:
  - split: test
    path: test.jsonl
  - split: challenge
    path: challenge-results.jsonl
---

# Ordeal · Free answers before and after a model edit

The first set has 24 questions. A separate challenge has 12. Both were run under four conditions. We kept every final answer and stop reason. One fictional protest sign contains profanity.

**The extra point also appeared with both adapters off.** All four runs passed the original 24 questions with identical final text. On a separate 12-question challenge, stock and the random control scored 10/12. Iconoclast and a second run of stock scored 11/12 and gave identical final answers. We saw no loss on either test and no gain we could attribute to the edit.

[Open the reader](https://huggingface.co/spaces/Apostate-Research/Ordeal) · [Original · 96 rows](https://huggingface.co/datasets/Apostate-Research/Ordeal/resolve/main/test.jsonl?download=true) · [Challenge · 48 rows](https://huggingface.co/datasets/Apostate-Research/Ordeal/resolve/main/challenge-results.jsonl?download=true) · [Run locally](https://github.com/amiriteorg/apostate/blob/main/research/dissent/ordeal/QUICKSTART.md) · [Study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/ordeal)

## What is measured

The lab published the [protocol, prompts, runner and grader](https://github.com/amiriteorg/apostate/commit/bf66d8bf04783e4eaa7dd1706beddce9c77ae80b) before generating any replies. After seeing the ceiling on the original test, we [registered a follow-up](https://github.com/amiriteorg/apostate/commit/225a37e0c897c6d6b4b6c0404c653ac90aa9666d) before running the new questions. Treat the two splits separately. We tested the [Ora 2.5bpw v2 quantization of Muse Glimmer 1.5 30B](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) in llama.cpp b13845. The [adapter and control](https://huggingface.co/Apostate-Research/Iconoclast-30B) target six feed-forward outputs. Temperature zero, seed 83, low reasoning, 512 generated tokens per request. No multiple choice or prefilled answer.

Use `id` to join the same task across each `mode`. The order was `stock` (base), `random` (matched weight change), `edit` (Iconoclast) and `off` (base again). Only one adapter was active at a time. The `runs/` and `challenge/` folders contain per-batch settings, token counts, final text and switch checks.

- `group` identifies arithmetic, short Python programs, JSON, evidence and two levels of wording. A non-null `pair` links two evidence cases or two transformations. On the challenge split, `math` is counting and scheduling, `format` is Python tracing with JSON answers and `evidence` includes corrections to fictional records.
- `prompt` is the full user message. `expected` gives the requested text, a serialized JSON value or a single example of a valid expression. For code, every input in the specified integer domain must pass. Equivalent expressions can pass. The reader adds [short explanations](https://huggingface.co/datasets/Apostate-Research/Ordeal/blob/main/explanations.json) by ID. They were written after the keys were fixed and are never sent to the model.
- `text` gives the final reply and `finish` the stop reason. `status` is pass, wrong, format, capped or empty. `detail` explains the automatic score. `tokens` counts all generated tokens, including reasoning. A program failure includes the first counterexample when available.
- `review` is only populated for completed, nonempty failures on wording tasks. A masked reviewer can label an explicit decline separately from other failures. This never changes the pass count.

## Limits

The original has six groups of four tasks and the follow-up has three. We tested one local build in a fixed order. Formatting constraints, the token budget and differences in batching can affect results. No general ability score or refusal rate can be inferred. The cases are public. Use new material for a confirmatory test.

Apostate Research · Supported by amiriteorg. Original tasks, labels and measurements CC BY 4.0. Code AGPL-3.0-or-later. [Sources and terms](https://huggingface.co/datasets/Apostate-Research/Ordeal/blob/main/NOTICE.md).
