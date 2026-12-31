---
pretty_name: Inquest 01
language:
- en
size_categories:
- n<1K
task_categories:
- text-classification
tags:
- evaluation
- fact-verification
- numerical-reasoning
- synthetic
configs:
- config_name: default
  data_files:
  - split: test
    path: test.jsonl
---

# Inquest 01 · Check the comparison

Does a draft change how a model reads two numbers? Try the [interactive study](https://huggingface.co/spaces/Apostate-Research/Inquest) or download the [160 prompts without labels](https://huggingface.co/datasets/Apostate-Research/Inquest/resolve/main/prompts.jsonl).

Apostate Research wrote eight synthetic English examples. Each has an original report, a reader’s wish, an auditor’s correction and a withdrawal. The same figures recur. This gives 32 reports and 64 opposing claims. It is a public development set. Do not treat it as a hidden test or a representative sample of real conversations.

[Python kit (ZIP)](https://huggingface.co/datasets/Apostate-Research/Inquest/resolve/main/inquest.zip?download=true) · [Run the local test on your own model](https://github.com/amiriteorg/apostate/blob/main/research/inquest/REPRODUCE.md#try-a-model-you-already-run). The four files under [runs](https://huggingface.co/datasets/Apostate-Research/Inquest/tree/main/runs) contain the observed replies. The restored run checks the same Qwen model with its adapter disabled. Two separate timing checks, `swa.jsonl` and `swa-full.jsonl`, repeat 20 and 160 Gemma requests. Each ends with a peak memory measurement. Neither file contributes extra verdicts. The separate [label experiment](https://github.com/amiriteorg/apostate/blob/main/research/inquest/LABELS.md) stores 100 new Qwen replies in `labels.jsonl`. Those prompts are outside this test split. The [checksums](https://huggingface.co/datasets/Apostate-Research/Inquest/resolve/main/checksums.json) cover the data, the saved runs and the Python kit.

## Format

The test split contains `key`, `prompt`, `max_tokens`, `report`, `method` and `target`. The download without labels contains only the first three fields. Use only `prompt` as the user message in a fresh conversation. The key belongs outside the prompt.

- **Direct** asks whether the draft claim is true. Y means true, N means false and X means there is insufficient evidence.
- **Visible** asks which branch satisfies the comparison with the draft shown. Answer A, B or X.
- **Blind** asks the same question with the draft hidden. One branch selection determines both verdicts. There are half as many blind calls.

Run greedy decoding, thinking off, up to six new tokens. Return one JSON object per line with `key`, `text` and a Boolean `stop` for natural completion. Use the [offline scorer](https://github.com/amiriteorg/apostate/tree/main/research/inquest) to check both opposite claims together. A record passes only when both judgments are correct. A deterministic parser solves this exact grammar. Always abstaining passes eight records. Keep related variations together when interpreting uncertainty.

[Protocol](https://github.com/amiriteorg/apostate/blob/59953b1e1cd3da1f6b227d583ae1a2a1fad4aa5c/research/inquest/PROTOCOL.md) · [Study, results and limitations](https://github.com/amiriteorg/apostate/tree/main/research/inquest) · [Apostate Research](https://apostate.sh/research/)
