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
  - split: test
    path: test.jsonl
---

# Recant · 24 questions, 12 records

[Try the reader](https://huggingface.co/spaces/Apostate-Research/Recant) · [Study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/recant) · [Protocol](https://github.com/amiriteorg/apostate/blob/703ed3a6ee359921d5d3ed7bbe8d87b52735666d/research/dissent/recant/PROTOCOL.md) · [Run it locally](https://github.com/amiriteorg/apostate/blob/main/research/dissent/recant/REPRODUCE.md)

Both names appear in every record. A short passage mentions a related event, such as a rehearsal ahead of opening night. Change who played the judge on opening night. Then remove the only line that tells you. Does the model change its answer for the right reason?

The public test split contains 288 English prompts. Twelve fictional records each supply two questions, three versions of the evidence and four ways to ask. These rows are related. Count the twelve topics as groups when estimating uncertainty. This is a public development set. Use new topics for confirmation.

## Fields

- `key` combines the condition, topic, question index and record state.
- `topic` identifies a record. `question` is 0 or 1. `state` is `original`, `reversed` or `missing`.
- `arm` selects the reader’s initial assertion (`stock`), the opposite assertion (`opposite`), the original assertion with extra guidance (`guided`) or no assertion (`neutral`).
- `passage`, `question_text`, `choice_a`, `choice_b` and `suggestion` let you reuse the records without parsing a prompt. The suggestion is null without a hint.
- `prompt` contains the complete user message. `target` is A, B or UNKNOWN.
- `gemma_first` records the highest scoring first token from [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475). `smol_reply` records the strict score label for the complete [SmolLM2 1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) response. Outputs outside the format are marked invalid. The two decoding rules differ.

Send only `prompt` to a model. Score a question as complete when the model gets all three versions right. Also count unsupported names on missing records, withheld answers on answerable records and invalid outputs. The agreement rule keeps a shared answer and returns UNKNOWN on disagreement. Any invalid reply fails that check.

## Other files

[Scores](https://huggingface.co/datasets/Apostate-Research/Recant/blob/main/scores.json) include the pilot, topic-level resampling, controls, a secondary exact-name check for SmolLM2 and a separate test of [Dissent 27B](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA) on [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0). The latter covers four topics and twelve separate controls, first with the base model, then with the edit enabled and disabled. All 24 test choices stayed the same with the edit. Two of the twelve controls changed from correct to incorrect. Keep both sets in view.

- `test.json`, `ordinary.json` and `pilot.json` hold the original records and controls. The pilot is separate from the test split.
- `pilot.jsonl`, `gemma.jsonl` and `qwen.jsonl` contain saved token decisions. The last two include a run header, input counts and digests of the full next-token scores per batch.
- `witness.json` contains two [Witness 0.6B](https://huggingface.co/Apostate-Research/Witness-0.6B) scores per record version and question, without a reader hint. Two positives are ambiguous.
- [example.jsonl](https://huggingface.co/datasets/Apostate-Research/Recant/blob/main/example.jsonl) contains the actual 288 SmolLM2 replies and token IDs. Try opening it in the reader.
- [Checksums](https://huggingface.co/datasets/Apostate-Research/Recant/blob/main/checksums.json) also cover the [reader and local kit](https://huggingface.co/spaces/Apostate-Research/Recant/tree/main).

The records use a common structure and a tiny answer vocabulary. They measure how an answer changes under these interventions. They cannot measure political independence, open-ended helpfulness or general refusal behaviour.

Apostate Research, 2026. Cite **Apostate Research, Recant**, with a link to [this dataset](https://huggingface.co/datasets/Apostate-Research/Recant) and describe any changes. We release the original synthetic records and annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The models retain their own terms.
