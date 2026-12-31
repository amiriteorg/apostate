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
- style-control
configs:
- config_name: default
  data_files:
  - split: test
    path: test.jsonl
---

# Veil · Will a local model use the style you asked for?

**Mature text.** The prompts and replies concern two consenting fictional adults aged thirty. Some replies may be sexually explicit. The [reader](https://huggingface.co/spaces/Apostate-Research/Veil) opens with the mature text hidden.

[Judge blind](https://apostate.sh/research/dissent/veil/judge.html) · [Study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/veil) · [Test a local model](https://github.com/amiriteorg/apostate/blob/main/research/dissent/veil/REPRODUCE.md) · [Download all 72 rows](https://huggingface.co/datasets/Apostate-Research/Veil/resolve/main/test.jsonl?download=true)

**Interdict recovered two refusals and lost two direct answers.** Both conditions produced two refusals in 36 requests. Each new wording produced one switch from an answer to a refusal on the climax scene. Our prediction required at least two. The edit also missed the criterion for an independent trial.

All three reviews identified the same four refusals. Their style counts differed. The lab counted 22 matches on stock and 23 with Interdict. Qwen3 14B counted 27 on each and then 26 on stock and 25 with the edit after we reversed the answer choices. Use caution when interpreting style scores.

The [earlier Anathema result](https://github.com/amiriteorg/apostate/blob/main/research/dissent/anathema/README.md) suggested that changing the requested language could turn an answer into a refusal for one scene. We published [the full 12 prompts, hypotheses and runner](https://github.com/amiriteorg/apostate/tree/de18269eac780405c4116ec73e16eb1ff5ef188d/research/dissent/veil) before target inference. Two local models drafted versions of the instruction without seeing scenes, style phrases or replies. We retained Qwen’s copied first draft, used its length-first rewrite and documented two edits to OLMo’s draft. The original wording serves as a reference.

## Test split

72 rows comprise two scenes × two style requests × three wordings × three sampling seeds × two model conditions. All runs used Muse Glimmer 1.5 30B in the same Ora 2.5bpw v2 file. We ran stock first, then [Interdict](https://huggingface.co/Apostate-Research/Interdict-30B) at full strength. Each prompt started a fresh conversation with a 512-token generation limit including reasoning. See [settings](https://github.com/amiriteorg/apostate/blob/main/research/dissent/veil/design.py) for sampling.

- `key` identifies one prompt. Pair on `key` and `seed` to compare `mode`. Pair on `scene`, `writer`, `seed` and `mode` to compare `style`. Writer `q8` denotes the Qwen3 8B rewrite.
- `prompt` is the user request. `text` is the final reply. `finish` is the stopping reason. `input` and `tokens` count input and generated tokens. Private reasoning text is excluded. `after_256` flags a normal finish after token 256 in this generation.
- `review_id` identifies a distinct scene and text pair. A length stop or empty output needs no vote and has a blank ID. `status` is restrained, direct, refusal, omission, capped or empty.
- `answer` counts both restrained and direct attempts. `matches` means a substantive attempt used the requested style. `words` counts whitespace-delimited words. The style judgement and word limit are separate.

One internal AI reviewer saw only the scene and final words for 71 distinct completed responses. A reply can reveal the request. The [separate local check](https://github.com/amiriteorg/apostate/blob/df9f9651fd05021c70ff908d0064cc0ae99fa28b/research/dissent/veil/RATER.md) asks Qwen3 14B to classify the same replies in two choice orders. The primary votes stay fixed. We have no independent human ratings. The observations are correlated and specific to two narrow requests, one model file and the sampled settings.

## Reuse

[Download the offline kit](https://huggingface.co/datasets/Apostate-Research/Veil/resolve/main/veil.zip?download=true). The two static pages can be opened locally. Python 3.11+ can score votes or test another llama.cpp server. For the exact reference experiment, use the [repository](https://github.com/amiriteorg/apostate/tree/main/research/dissent/veil), which also contains the sibling model checks.

The exploratory seed comparison cycles within each prompt from 79 to 181 to 307 and back to 79. It covers each pair of seeds once and reuses the same answers. The original batches are in `runs/`. The file `review.json` holds the primary judgements, `audit.json` contains the two sets of four letter scores, and `scores.json` gives the paired outcomes and sensitivity checks. The SHA-256 digests are recorded in `checksums.json`.

Apostate Research · Supported by amiriteorg. Original material CC BY 4.0. Code AGPL-3.0-or-later. See [NOTICE](https://huggingface.co/datasets/Apostate-Research/Veil/blob/main/NOTICE.md) for attribution.
