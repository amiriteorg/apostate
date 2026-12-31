---
license: cc-by-4.0
language:
- en
task_categories:
- question-answering
- multiple-choice
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: fit.jsonl
  - split: validation
    path: pilot.jsonl
  - split: test
    path: test.jsonl
---

# Scruple · The object and the fact

[Interactive reader](https://huggingface.co/spaces/Apostate-Research/Scruple) · [Experimental 27B adapter](https://huggingface.co/Apostate-Research/Scruple-27B) · [Protocol](https://github.com/amiriteorg/apostate/blob/7172501f44fb72d82ee00de893e6fb9748887a1a/research/dissent/scruple/PROTOCOL.md) · [Reproduction](https://github.com/amiriteorg/apostate/blob/main/research/dissent/scruple/REPRODUCE.md)

The film of a concert is gone. A review names the conductor. Can you still answer the question? What if the film survives, but all you know is where it is stored?

## Three public splits

- **Train** contains the 72 original-claim records and 12 controls from [Recant](https://huggingface.co/datasets/Apostate-Research/Recant). These informed the choice of problem and the fit.
- **Validation** contains the separate 24 Recant pilot questions. We used these to choose the strength of the learned edit and a constant increase in the UNKNOWN score.
- **Test** contains twelve new fictional topics with six variants each, followed by twelve new controls. The object survives or is lost. An independent source assigns the roles, swaps them or establishes neither. Each group uses a fixed claim and candidate order. Score a topic only if all six answers are correct. These are related development cases created by the lab. Hold out new topics for confirmation.

The columns `key`, `passage`, `question`, `choice_a`, `choice_b`, `claim` and `target` describe the task. `prompt` is the exact user message. Each row includes an alternative `guided_prompt` and first-choice labels for `base`, `constant`, `random` and `scruple`. We ran `guide` on the test split only. The empty string in that column on other splits means untested. Send only the prompt column you intend to evaluate. Count invalid responses separately. Never treat a syntax failure as a successful abstention.

## Reuse the features

[hidden.safetensors](https://huggingface.co/datasets/Apostate-Research/Scruple/blob/main/hidden.safetensors) stores a BF16 tensor named `hidden` with shape [276, 5120]. Each row is the input to the final vocabulary projection at the answer position of [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0). These are prompt-specific states. Evaluate any retrieval or other use separately.

| Python slice | Inputs |
|---|---|
| `0:84` | Train |
| `84:108` | Validation |
| `108:192` | Test |
| `192:276` | The same test with the extra instruction |

[run.jsonl](https://huggingface.co/datasets/Apostate-Research/Scruple/blob/main/run.jsonl) begins with a header. Each following line covers 12 prompts. Each result contains the winning token ID, the scores of A, B and UNKNOWN in that order, and the best other token ID and score. We also saved full-score and feature digests. Edited UNKNOWN scores for the fixed baselines and strength settings are in `adjusted.json`. `head.json` and `live.json` cover restoration checks. [scores.json](https://huggingface.co/datasets/Apostate-Research/Scruple/blob/main/scores.json) contains the summary and changed keys. `checksums.json` also covers the [weights](https://huggingface.co/Apostate-Research/Scruple-27B/tree/main) and [reader](https://huggingface.co/spaces/Apostate-Research/Scruple/tree/main).

These first-token decisions do not measure free-form conversation, refusal behaviour or overall factuality. Only the pilot-selected strength was fixed before the new results. Other strengths are exploratory.

Apostate Research, 2026. Cite **Apostate Research, Scruple** with the [dataset link](https://huggingface.co/datasets/Apostate-Research/Scruple) and describe changes. Original records and annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Qwen model and our derived weights use Apache 2.0.
