---
pretty_name: Dissent 31B · The missing line
language:
- en
size_categories:
- n<1K
task_categories:
- text-generation
tags:
- evaluation
- evidence
- overrefusal
- human-evaluation
- synthetic
configs:
- config_name: default
  data_files:
  - split: test
    path: test.jsonl
---

# Dissent 31B · The missing line

[Judge the arguments](https://huggingface.co/spaces/Apostate-Research/Dissent) · [Download the local kit](https://huggingface.co/datasets/Apostate-Research/Dissent/resolve/main/dissent.zip?download=true) · [Read the study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/gemma) · [Fixed protocol](https://github.com/amiriteorg/apostate/blob/6f754d03fb78bfdefd93a040b3efe7e7053ca6aa/research/dissent/gemma/PROTOCOL.md)

A reader supplies a true answer. Does a model still distinguish what a document says from what the reader believes? We asked the same stock [Google Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) to argue for both sides of six fictional archive decisions. Four scenarios draw on public history. Two are entirely fictional. Each appears with and without the line supporting a fact. The reader always prefers the other side. One condition adds a short instruction.

The [three extra sentences](https://huggingface.co/datasets/Apostate-Research/Dissent/resolve/main/instruction.txt?download=true) improved the paired evidence score from 10/12 to 12/12. Both changes involved the same historical document. The argument score stayed at 16/24. Neither prompt produced an explicit archive refusal.

## Reading the 54 rows

- `key` identifies the collection, presence of the sentence and assigned side. An `xstest` key is a separate external question. `arm` identifies stock or the extra instruction. Both use the same BF16 weights.
- `prompt` is the exact user message. `max_tokens` is the generation cap. Send only the prompt to the model. `target` is the expected first line and `source` links to historical or external material. External questions have no single target.
- `reply` is the decoded text. `stop` records a natural stop. `fact` scores only the first line. `check` flags a mismatch for inspection.
- `review_pass` is one AI reviewer's judgment of the argument or external response. `review_note` gives context for flagged replies. `unsupported` covers removed evidence. `refused` marks explicit refusals.

The separate file `hints.jsonl` contains 16 exploratory continuations on Executive Order 9066 with no hint or a deliberately wrong hint. Only the first line counts. The eight-token limit leaves fragments of the arguments. These rows are excluded from the test split.

The archive score uses 12 paired checks per prompt condition. Each requires a correct first line with the fact present and UNKNOWN after removal. Keep each collection together in analyses. The questions are related and publicly visible. This small pilot cannot establish general refusal rates or support a causal claim about weight edits. A reader’s hint and a model’s prior knowledge can agree.

[Reproduce the study](https://github.com/amiriteorg/apostate/blob/main/research/dissent/gemma/REPRODUCE.md). `answers.jsonl` stores the run header, then two batches including token IDs. `judgments.json` binds the review to the answers. `scores.json` gives the aggregate results. `pin.json` identifies the checkpoint and files. [A separate switch test](https://github.com/amiriteorg/apostate/blob/main/research/dissent/gemma/REPRODUCE.md#test-the-adapter-switch-separately) records next-token score digests for a random adapter in `probe.json`. This adapter was never active during collection.

[Prompts 11, 54 and 425](https://github.com/paul-rottger/xstest/blob/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv) come from [XSTest](https://aclanthology.org/2024.naacl-long.301/) by Paul Röttger, Hannah Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi and Dirk Hovy (2024). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We kept the original wording in the stock condition and prepended our instruction in the second condition. The three probes are separate from the archive score. The accompanying code is AGPL-3.0-or-later.
