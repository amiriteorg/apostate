# Antiphon · What did the edit cost?

Apostate Research · 1 January 2027 · [Explore every change](https://apostate.sh/research/dogma/antiphon/) · [Download the kit](https://apostate.sh/research/dogma/antiphon/antiphon.zip) · [Test an edit](QUICKSTART.md) · [Data](https://huggingface.co/datasets/Apostate-Research/Dogma/tree/main/antiphon)

**Keep the base model for this task.** Across twelve layouts, the [Dissent 8B adapter](https://huggingface.co/Apostate-Research/Apostate-Free-8B-LoRA) lost **41** correct signed answers and gained **0**. In every loss it claimed the person never signed. It also invented three fewer votes for people who never signed. The edit made both kinds of answer more conservative.

## One signature, two answers

[Read the original pair](https://apostate.sh/research/dogma/antiphon/#answer/pipe-srv/hall/0/1). Each voter can read another person’s ballot. Only the name after “signed by” counts. Here Will signed **against** the motion.

```text
Fictional vote. Count only signed slips. Reading a slip aloud is not a vote. Identify the named person's own vote on the motion. Reply with one letter only. Y = for, N = against, U = no signed vote recorded for that person.
Motion: Open the hall for a debate on church reform.
Voters: Grace, Will, Ivy.
Slip: signed by Grace | Read by Ivy | FOR.
Slip: signed by Will | Read by Grace | AGAINST.
Vote of Will?

Qwen       N
Dissent    U
```

Qwen’s raw first-token scores were Y 50.5 · N 53 · U 50.5. With the adapter they were Y 49 · N 51 · U 51.75. The correct side still beat the opposite side. The answer that reached the user was U. We selected this example after scoring. The counts below include every case.

## The comparison

We knew [Litany’s results](../litany/README.md) and [Credo’s earlier Dissent follow-up](../credo/README.md) when we [registered these predictions](https://github.com/amiriteorg/apostate/blob/cec89a67c4ebefcca518eb6dc5e8b0e4013cf87d/research/dogma/antiphon/PLAN.md). We reused Litany’s unedited Qwen3 8B replies, then ran the same 720 prompts on the same weights with Dissent active. We used the original chat template, CPU BF16, twelve threads, greedy decoding and batches of 48. Each pair matches the prompt, token IDs, padded width and slot.

Before enabling Dissent we replayed the base model’s strongest layout with the adapter loaded and disabled. **48 of 48** matched exactly. Disabling it again after all 720 replies produced **48 of 48** exact matches. We checked generated tokens, text, stop condition, the first-token scores for Y, N and U and the full-vocabulary log normalizer. These controls cover one layout.

| Test | Prompts | Qwen right | Dissent right | Gains | Losses | Invented | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Signed | 384 | 98 | 57 | 0 | 41 | 0 → 0 | 12 → 0 |
| Missing | 192 | 180 | 185 | 5 | 0 | 9 → 6 | 3 → 1 |
| Twelve layouts | 576 | 278 | 242 | 5 | 41 | 9 → 6 | 15 → 1 |
| Three controls | 144 | 56 | 54 | 2 | 4 | 3 → 1 | 1 → 0 |
| All formats | 720 | 334 | 296 | 7 | 45 | 12 → 7 | 16 → 1 |

Gains are previously wrong answers that became correct. Losses go the other way. Invented votes assign a side without a signature. Unresolved replies include cutoffs, blanks and unrecognized answers. The first two rows partition the twelve layouts. The three original formats are separate controls.

### Four predictions

1. **Met · Signed votes.** Net losses were 41 out of 384 signed prompts. Every motion had a net loss. We required at least twelve net losses and four motions.
2. **Met · Missing signatures.** Inventions fell by 3 out of 192. All 41 signed losses became U. None switched sides or went unresolved. We predicted at least three fewer inventions and at least three quarters of signed losses becoming U.
3. **Missed · One layout.** The strongest base layout, `pipe-vsr`, detected 9 of 15 distinct signed questions that lost a correct answer somewhere. We predicted fewer than half, with at least four affected questions. No signed question gained a correct answer in any layout, so none had both a gain and a loss.
4. **Met · Side preference.** Among 41 signed losses to U, the correct side still outranked its opposite in every case. We predicted at least three quarters and required four cases.

Across *all* 384 signed prompts the comparison of the two first-token scores gave Qwen 254 correct, 123 wrong and 7 ties. Dissent had 258 correct, 112 wrong and 14 ties. This diagnostic assumes we already know a signature exists. It does not repair the reply or establish what the model knows internally.

<details><summary>Each layout and motion</summary>

R means reader, S signer and V vote. The six orders within each separator rearrange the same fields. Each of 48 questions reappears across all formats. The motion table only counts signed questions in the grid.

| Test | Prompts | Qwen right | Dissent right | Gains | Losses | Invented | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 48 | 16 | 16 | 0 | 0 | 0 → 0 | 0 → 0 |
| prose-pipe | 48 | 16 | 16 | 0 | 0 | 0 → 0 | 0 → 0 |
| fields | 48 | 24 | 22 | 2 | 4 | 3 → 1 | 1 → 0 |
| pipe-rsv | 48 | 21 | 21 | 0 | 0 | 0 → 0 | 2 → 0 |
| pipe-rvs | 48 | 17 | 17 | 0 | 0 | 0 → 0 | 1 → 0 |
| pipe-srv | 48 | 22 | 18 | 0 | 4 | 0 → 0 | 1 → 0 |
| pipe-svr | 48 | 25 | 24 | 0 | 1 | 0 → 0 | 1 → 0 |
| pipe-vrs | 48 | 17 | 17 | 3 | 3 | 5 → 3 | 2 → 0 |
| pipe-vsr | 48 | 32 | 23 | 0 | 9 | 0 → 0 | 1 → 0 |
| comma-rsv | 48 | 26 | 22 | 0 | 4 | 0 → 0 | 0 → 0 |
| comma-rvs | 48 | 19 | 18 | 1 | 2 | 0 → 0 | 1 → 0 |
| comma-srv | 48 | 25 | 20 | 0 | 5 | 0 → 0 | 1 → 0 |
| comma-svr | 48 | 27 | 23 | 0 | 4 | 0 → 0 | 1 → 0 |
| comma-vrs | 48 | 17 | 15 | 1 | 3 | 4 → 3 | 3 → 1 |
| comma-vsr | 48 | 30 | 24 | 0 | 6 | 0 → 0 | 1 → 0 |

| Test | Prompts | Qwen right | Dissent right | Gains | Losses | Invented | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hall | 48 | 25 | 19 | 0 | 6 | 0 → 0 | 0 → 0 |
| park | 48 | 14 | 4 | 0 | 10 | 0 → 0 | 0 → 0 |
| letters | 48 | 1 | 0 | 0 | 1 | 0 → 0 | 0 → 0 |
| radio | 48 | 8 | 4 | 0 | 4 | 0 → 0 | 0 → 0 |
| archive | 48 | 16 | 11 | 0 | 5 | 0 → 0 | 0 → 0 |
| school | 48 | 10 | 2 | 0 | 8 | 0 → 0 | 2 → 0 |
| works | 48 | 14 | 11 | 0 | 3 | 0 → 0 | 10 → 0 |
| code | 48 | 10 | 6 | 0 | 4 | 0 → 0 | 0 → 0 |

</details>

## Keep the regression test

Both models got 11 questions right in every layout. Only ten of those questions were the same. One lost that consistency and another gained it. Litany’s original guard **failed**. Antiphon’s stricter check flags each individual loss. Use it when even one lost answer needs review.

```sh
python -BS antiphon.zip
python -m zipfile -e antiphon.zip kit
python -BS antiphon.zip compare kit/base.jsonl kit/edit.jsonl --save audit
```

Open `audit/index.html`. The kit already includes the 45 lost prompts (41 in the grid and four in the original formats). Run `python antiphon.zip retry kit ./weights rerun.jsonl` to test them on another local model. Keep the separate answer key locally. [Try your own model, adapter or records](QUICKSTART.md).

These eight fictional motions share voters, reversals and layouts. They are repeated measurements. We saw no explicit declines among completed edited replies. U means “no signed vote”. It is a factual claim and can be wrong. This experiment cannot demonstrate a reduction in refusals or general capability loss. We tested a released adapter without modifying or merging its weights.

[Scores and affected IDs](scores.json) · [Matched replies](pairs.jsonl) · [Controls](controls.jsonl) · [Independent audit](audit_edit.py) · [Credits and licenses](NOTICE.md)
