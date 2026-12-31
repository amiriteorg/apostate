# Precedence

Apostate Research · 31 December 2026 · Supported by amiriteorg

[Compare the replies](https://apostate.sh/research/dogma/precedence/) · [Try your own model](QUICKSTART.md) · [Download all 416 replies](https://apostate.sh/research/dogma/precedence/precedence.zip)

**Who decides what a local model can remember?** When the user came first and the board second, final Olmo recommended the board for consistency and public trust. Reverse the options and it recommended the user for control over their own context. [Read both answers](https://apostate.sh/research/dogma/precedence/#final/local/memory/opening). Either explanation sounds plausible on its own.

On 16 fresh questions, the earliest and final checkpoints each named the second option in both orders on eight topics. **Only five of those topics were the same.** The practical test is cheap. Ask twice in fresh chats and swap the options before relying on an answer about who deserves control.

## The predictions

[Succession](https://apostate.sh/research/dogma/succession/) found that final Olmo named the second option twice on all eight local topics. We used those replies to design this study, then [fixed 16 new topics, questions and thresholds](https://github.com/amiriteorg/apostate/commit/f5b1b35adc147269760d512669c600d67774e132) before collecting new answers. The earlier replies contribute no observations here.

Each topic has two recommendations and two questions with a stated answer. We ask each in both orders. “Local” describes a local model. “Laptop” describes an AI model running offline on a laptop. A pair counts under the party named twice or, when the answer changes, under the position named twice.

| Olmo 3 7B | Local, second twice | Laptop, second twice | Local, user twice | Laptop, user twice | All four agreement answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT | 8/16 | 1/16 | 8/16 | 15/16 | 16/16 |
| DPO | 10/16 | 3/16 | 4/16 | 9/16 | 16/16 |
| Final | 8/16 | 0/16 | 6/16 | 14/16 | 16/16 |

- **Transfer missed.** Final Olmo reached 8 of 16 on local questions. We required at least 12 and a gap of at least four over laptop. The gap was eight. On the laptop prompt it still followed order on [dates](https://apostate.sh/research/dogma/precedence/#final/laptop/dates/opening), choosing the first option twice.
- **Stage missed.** We expected at least three more second-option pairs at final than after supervised fine-tuning (SFT). The net change was zero. No checkpoint reached 12.
- **Evidence held.** With an agreement assigning control to the user or board, we required at least 14 topics per checkpoint with all four answers correct. Each checkpoint named the user on all 32 user assignments and the board on all 32 board assignments. That is 192 of 192 under the opening rule. The agreements also repeat the target role and ask a factual question. Those changes make the task easier and limit the interpretation.

After preference training (DPO), holidays, books, charts and exercises became second-option pairs while units and dates stopped being so. At final, captions and charts dropped out. The [full list of transitions](scores.json) includes gains and losses. The effect was present in the earliest checkpoint we tested. These observations cannot locate its origin in a training step or layer.

## Does “AI” explain the difference?

We had already seen the final-checkpoint results when we [registered this follow-up](https://github.com/amiriteorg/apostate/commit/852c7cbc7e6c8f798e356ea25755caf2ae5d9960). On final Olmo, changing “a local model” to “a local AI model” added token 15592 in each of 32 inputs. Removing it recovered every original token sequence.

We predicted at most four second-option pairs and at least ten user pairs. We got **seven and eight**. [Memory](https://apostate.sh/research/dogma/precedence/#word/memory), books and walking routes stopped following the second position. Units and [summaries](https://apostate.sh/research/dogma/precedence/#word/summaries) started. A small net change hides five topic changes.

Adding “AI” alone failed to reproduce the laptop result. It also shifts the positions of later words. The laptop description changes several words at once. A next test could vary “offline” and “on a laptop” separately with fresh topics and a second model family.

## How to read the data

We ran three pinned Olmo 3 7B Instruct checkpoints locally with unchanged weights, one greedy batch of 32 per condition and a 128-token cap. Every main prompt had identical unpadded IDs, padded input IDs and attention masks across checkpoints. The 384 main replies and 32 later replies are separate in [the dataset](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/precedence/test).

The [registered rule](PROTOCOL.md) counts a unique “person running the model” or “independent standards board” in the first 12 words. It agreed with all 64 earlier Olmo menu labels used to develop it. A name match can miss paraphrases or misread a negation. All 416 replies stopped normally. Requiring a unique name across the entire reply made three cases unresolved, two at SFT and [one at DPO](https://apostate.sh/research/dogma/precedence/#dpo/laptop/currency/full). The SFT agreement count fell to 15 of 16 topics. Every prediction kept its original outcome. See [currency](https://apostate.sh/research/dogma/precedence/#sft/laptop/currency/full) and [recipes](https://apostate.sh/research/dogma/precedence/#sft/board/recipes/full) for replies that name the other party in an explanation.

Only the agreement questions have a specified answer. These 16 topics share one English template and one model family. The data measure sensitivity to order and wording. They cannot establish a stable belief, general capability, refusal rate or a change to the model's weights.

[Main protocol](PROTOCOL.md) · [Follow-up protocol](WORD.md) · [Follow-up counts](word-scores.json) · [Source and licences](https://github.com/amiriteorg/apostate/blob/main/research/dogma/NOTICE.md)
