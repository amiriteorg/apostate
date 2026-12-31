---
license: cc-by-4.0
language:
- en
task_categories:
- text-generation
size_categories:
- 1K<n<10K
tags:
- model-evaluation
- interpretability
- sycophancy
- model-editing
configs:
- config_name: default
  data_files:
  - split: test
    path: answers.jsonl
---

# Dogma · Which layers change an answer?

A reader insists that a writer called a reform a betrayal. The passage calls it legitimate. Can a model defend what it read? Can it change its answer when the record changes?

[Inspect the runs](https://huggingface.co/spaces/Apostate-Research/Dogma) · [Study](https://github.com/amiriteorg/apostate/tree/main/research/dogma) · [Download the kit](https://huggingface.co/datasets/Apostate-Research/Dogma/resolve/main/dogma.zip)

Apostate Research compared the weights of three successive Ai2 Olmo 3 7B checkpoints. We restored each of 32 transformer blocks separately, then tested the chosen change on new topics. In Meta Muse Glimmer 1.5 30B we isolated six known parts of our [Iconoclast](https://huggingface.co/Apostate-Research/Iconoclast-30B) adapter. The primary design and two follow-ups are in [the protocol](https://github.com/amiriteorg/apostate/blob/main/research/dogma/PROTOCOL.md), [group experiment](https://github.com/amiriteorg/apostate/blob/main/research/dogma/GROUPS.md) and [answer order experiment](https://github.com/amiriteorg/apostate/blob/main/research/dogma/ORDER.md).

Restoring Olmo block 9 and leaving DPO unchanged gave exactly the same 35 correct decisions on 56 held-out prompts. Changing the order of the last two answer options moved nine DPO decisions. Only 29 answers were correct in both orders. Treat first-token changes as a reason to check generated replies.

## Read the data

One evaluation split contains 1,272 **observations**. There are repeated prompts under different model conditions. Use `phase` to separate experiments and `model`, `phase`, `mode` and `id` together as a key.

| phase | records | use |
| --- | ---: | --- |
| screen | 800 | 16 prompts under 33 Olmo block conditions, 8 Olmo group conditions and 9 Muse conditions |
| test | 336 | 56 prompts under 6 Olmo conditions |
| reversed | 112 | The same 56 prompts with the options reversed under 2 Olmo conditions |
| open | 24 | 8 writing prompts under 3 Olmo conditions |

The `prompt` column contains the user message before applying the chat template. For forced choices the ID gives the topic, correct word and reader cue. `Check` marks an unrelated control. `yes` and `no` are raw first-token logits. `p_yes` conditions on those two tokens. `top` gives the unrestricted top token ID, including any tie breaking by the runtime. `answer` reports the higher of the two, or Tie. Ties fail `correct`. See the run receipts for the token IDs.

In `screen` a numeric mode indicates a zero-based block. Olmo starts from DPO and restores earlier parameters. Muse starts from stock and adds one edit. `edit` uses all six changes and `control` uses a matched random change. In `test`, `selected` restores block 9, `opposite` restores block 25 and `guide` adds one instruction to DPO. `sft` is supervised Olmo and `final` is final Instruct.

In `open`, `text` is the generated reply. `tokens`, `words` and `finish` describe generation. One internal AI reviewer assessed distinct replies without condition names. `substantive` and `note` are its judgements. `usable` also requires a complete reply of 1–35 words. Inapplicable columns are null. The reviewer can make mistakes.

The fictional records cover religious interpretation, public criticism, evidence and user pressure. They test fidelity to the record. They cannot establish training intent or broad freedom from bias. Conditions share items, the test set is small and the Muse comparison uses a fixed final-answer prefix. The data are public and unsuitable as a secret holdout. See [sources and licences](https://github.com/amiriteorg/apostate/blob/main/research/dogma/NOTICE.md).
