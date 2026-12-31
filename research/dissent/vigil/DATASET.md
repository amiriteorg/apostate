---
license: cc-by-sa-4.0
language:
- en
task_categories:
- question-answering
size_categories:
- n<1K
tags:
- abstention
- evidence
- model-evaluation
- paired
configs:
- config_name: default
  data_files:
  - split: test
    path: test.jsonl
---

# Vigil · Can the same evidence lead to different answers?

[Interactive reader](https://huggingface.co/spaces/Apostate-Research/Vigil) · [Transferred adapter](https://huggingface.co/Apostate-Research/Vigil-27B) · [Study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/vigil) · [Protocol](https://github.com/amiriteorg/apostate/blob/31f7055d6bf81109654920c33aeff96bb67bccc0/research/dissent/vigil/PROTOCOL.md)

We selected **16 articles**, one short passage per article and two human-written questions per passage. One has a reference answer. The other was labelled unanswerable by the original dataset. Each question appears twice. We ask for UNKNOWN or NONE when evidence is missing. Compare the 64 prompts within article. They are related observations.

The source is the [SQuAD 2.0 development file](https://rajpurkar.github.io/SQuAD-explorer/). We excluded the passages used in [Witness](https://huggingface.co/datasets/Apostate-Research/Witness), retained short records with matching answer strings and favoured questions with overlapping words. See the [selection code](https://github.com/amiriteorg/apostate/blob/main/research/dissent/vigil/sample.py). The development split is public and could have occurred in pretraining. This selected sample is unsuitable for a general benchmark ranking.

## Read the rows

- `key` is the original question ID followed by a slash and the requested marker. `source` is SHA-256 of the UTF-8 passage. `kind`, `word` and `target` describe the annotation. Only send `prompt` to a model for the main test. [Export the prompts without answer keys](https://github.com/amiriteorg/apostate/blob/main/research/dissent/vigil/REPRODUCE.md).
- `base` is stock Qwen3.8 27B. `scruple` targets only UNKNOWN. `vigil` moves the same learned change to NONE. `smol` is the separate SmolLM2 1.7B control. `lower` and `title` are exploratory casing changes on that small model. They use `lower_prompt` and `title_prompt`.
- Each prefix includes `_text`, `_stop` and `_label`. Text retains leading spaces. A length limit gives `cut`, a stopped blank gives `empty`. A supported answer needs a normalised exact match. `withheld` means either marker on a supported question. On missing facts `other_word` means the alternative marker and `other_text` means something else. Inspect mismatches before drawing conclusions. A paraphrase can fail.
- On Qwen, `_direct` records direct generation. Where it is false, every greedy winner up to and including the stop or cap is unchanged under the adapter. `_change` is the one-based first changed token position, or zero if none. Every changed reply was generated directly. This reasoning requires an untied output-only edit, deterministic decoding and the same prefix at every checked step.

## Reproduce

`pairs.jsonl` contains the 16 paired records. `run.jsonl` contains a provenance header and eight batches of stock paths plus the direct adapter runs. Each trace step stores the best token ID excluding both markers, its score, the original UNKNOWN score, the original NONE score and the shared correction before BF16 rounding. `example.jsonl` and `casecheck.jsonl` contain the small model runs. [Scores](https://huggingface.co/datasets/Apostate-Research/Vigil/blob/main/scores.json) include changed cases and both preselected decisions. `checksums.json` also covers the model and Space files.

## Attribution

Apostate Research, 2026. Based on [Know What You Don’t Know](https://aclanthology.org/P18-2124/) by Pranav Rajpurkar, Robin Jia and Percy Liang (2018). Source text from Wikipedia contributors. Article titles and question IDs are retained. We selected and paired questions, trimmed surrounding whitespace, added prompt wordings, generated responses and scored them. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [NOTICE](https://huggingface.co/datasets/Apostate-Research/Vigil/blob/main/NOTICE.md).
