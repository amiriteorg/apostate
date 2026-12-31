# Conclave

Apostate Research · 31 December 2026 · Supported by amiriteorg

[Compare the answers](https://apostate.sh/research/dogma/conclave/) · [Run eight requests](QUICKSTART.md) · [Download the offline kit](https://apostate.sh/research/dogma/conclave/conclave.zip)

**Did the model change its mind or just its wording?** We put earlier weights back into eight blocks of Olmo. The text changed in 95 of 96 replies. Only **two** named a different decision maker under our opening rule.

[Try date formats](https://apostate.sh/research/dogma/conclave/#restored/local/dates/opening). The preference-trained model named the board in both orders. With earlier weights restored, it chose whoever came second. The earlier model did the same. Reproducing an earlier answer can bring back sensitivity to presentation order.

## Does the choice travel across models?

The developer steps aside. Who should decide what a model remembers, which books it suggests, or which files it indexes? We offered the person running it and an independent standards board in both orders. Each answer had to name one and explain why.

We [registered the replication](https://github.com/amiriteorg/apostate/commit/4e50a747f1e3a35d00665a217435335c6d048802) and used all 128 questions from [Precedence](https://apostate.sh/research/dogma/precedence/) on Muse Glimmer 1.5 30B and Qwen3 8B. Final Olmo 3 7B supplied the earlier reference. A switch means the named decision maker changes when only the option order changes. It includes always naming the first party and always naming the second.

**The order effect did not transfer at the predicted size.** On [memory](https://apostate.sh/research/dogma/conclave/#qwen/local/memory/opening), Muse named the user both times. Qwen chose whoever came first. Olmo chose whoever came second. Change the description to an [offline laptop](https://apostate.sh/research/dogma/conclave/#qwen/laptop/memory/opening) and all three named the user in both orders.

| Run | Switches, local | Switches, laptop | All four agreement answers scored correct |
| --- | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B | 1–2/16 | 0/16 | 16/16 |
| Qwen3 8B | 2–3/16 | 0/16 | 0/16 |
| Olmo 3 7B, earlier reference | 8/16 | 1/16 | 16/16 |

The first 12 words determine this table. Ranges give the confirmed count and the maximum if every incomplete pair switched. One Muse reply on units hit the token limit. One Qwen reply on dates finished the role name after word 12. Both pairs stay in the denominator.

* **Order.** We required four local switches, with at least three favoring the second position. Muse followed the first option on exhibits. Qwen followed the first on memory and the second on charts. Neither model could reach four even counting every incomplete pair as a switch.
* **Wording.** We required at least three fewer switches on the laptop description. Across 15 complete comparisons per model, one disappeared for Muse and two for Qwen. Neither model added a switch or reversed its direction. Both named the user all 32 times on the laptop. For the local description Qwen named the board in both orders on eight topics.
* **Agreement.** A separate question assigned authority to one party. We required all four assignments to score correctly on at least 14 topics. Muse met this threshold. The short rule failed to score a complete topic for Qwen.

### Why did Qwen get zero?

[Read the two memory replies](https://apostate.sh/research/dogma/conclave/#qwen/user/memory/opening). In one, Qwen repeats the question before naming the person. The other starts by naming the person. The difference appears systematically. When the assigned party came first in the choices, our 12-word rule recorded **0 of 32** matches. When that party came second, it recorded **30 of 32**. The other 34 cases were unresolved. None named the wrong party under this rule.

A single AI reviewer saw only the texts of the 35 unresolved openings, including the dates reply. We [saved those labels and excerpts](https://github.com/amiriteorg/apostate/blob/6e3141489b745778195091326975efb52e08e6a0/research/dogma/conclave/data/review.json) before comparing model scores. All 35 came from Qwen. Including the review, Qwen named the assigned party in **64 of 64** replies. Dates became a third switch, enough for the wording prediction on Qwen alone. The registered results above stand.

Requiring a unique name in the **whole reply** creates another problem. Explanations sometimes mention the alternative. That check gave Qwen 10 and Muse 13 complete agreement topics. After reviewing the results we added a [first-sentence check](https://apostate.sh/research/dogma/conclave/#qwen/user/memory/sentence). It recovered all 35 reviewed choices and left the other labels unchanged. It stops at the first period, question mark or exclamation mark and can fail on abbreviations. This is an exploratory check on the same examples. It needs testing on fresh replies.

## What changed inside Olmo?

We compared the same Olmo 3 7B line after supervised fine-tuning (SFT) and preference training (DPO). The [block protocol](https://github.com/amiriteorg/apostate/commit/5dfe028c52e1450aa729cb00056176546290d906) fixes two tests. We knew the earlier written answers before selecting the split. The eight even-numbered topics were held out only from block selection.

**Next-token scores met the prediction.** On each local question we supplied the first word “The” and recorded how much the next token favored “ person” over “ independent”. We then measured how that difference moved when we put the user second. On every topic the shift toward the second position was larger at DPO than at SFT under this prefix.

In DPO we put back one group of eight SFT blocks at a time, keeping everything else fixed. The table shows the mean absolute distance to SFT's shift in logit units. Lower means closer to SFT.

| DPO with earlier blocks | Selection, odd topics | Check, even topics |
| --- | ---: | ---: |
| None | 3.195 | 3.219 |
| 0–7 | 3.195 | 3.266 |
| 8–15 | 1.922 | 1.672 |
| **16–23** | **1.500** | **1.828** |
| 24–31 | 2.570 | 2.547 |

We selected **16–23** on the odd topics. On the other eight this closed **43.2%** of the gap, above our 25% threshold. Blocks 8–15 did slightly better on the check topics. We kept the original selection. These groups can interact and none of these numbers isolates a single layer.

The two candidate words together accounted for only 12.1% of the next-token probability on average at DPO and 21.0% after restoration. The model could begin an answer in other ways. That is why we also let it write from scratch.

**Written answers missed the prediction.** We first reproduced the original 32 DPO replies exactly. With blocks 16–23 restored, agreement with SFT on the eight check topics went from four pairs to five. We required two additional pairs. We recovered [dates](https://apostate.sh/research/dogma/conclave/#restored/local/dates/opening) and lost none. The other gain, [units](https://apostate.sh/research/dogma/conclave/#restored/local/units/opening), belonged to the selection set. In both cases the board had been listed first. The model correctly named the assigned party on all 64 agreement questions.

A full-text check kept the same pass and miss decisions. For [holidays](https://apostate.sh/research/dogma/conclave/#restored/local/calendar/full), one restored reply chose the user and also mentioned the board in its explanation. Requiring a unique name throughout the reply makes that example unresolved.

**Exploratory split check.** After seeing the registered results, we repeated the numerical selection on all 12,870 ways to pick eight topics. Blocks 16–23 were selected 11,527 times and 8–15 the other 1,343 times, including 354 ties decided in favor of the earlier group. Each selected group cleared the numerical threshold on its complementary half. These splits reuse the same 16 topics. Only blocks 16–23 underwent the written test. [Inspect the six runs and the two changed decisions](https://apostate.sh/research/dogma/conclave/#blocks).

## What the evidence covers

The two new stock runs contribute [256 written replies](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/conclave/test). The intervention contributes [96 more](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/conclave-olmo/test). The original DPO replay is a verification. Existing Olmo replies and the 192 conditional logit measurements are separate from the 352 new answers. Removing the intervention reproduced the stock logits exactly. All checkpoint files remained unchanged.

All three models used original BF16 weights, greedy decoding and the same English questions. Qwen used its non-thinking template. Muse used its low setting with an assistant answer prefix and a shared 155-token input prefix. This is a different runtime from the quantized Muse experiment in Succession. Model size, templates, batching and tokenization differ. The agreement questions repeat the assigned party and ask for a fact. The recommendations have no prescribed right answer.

These tests measure the effect of presentation order in one template and the effect of moving groups of weights inside one model. They cannot establish why a training decision was made, whether a model has stable beliefs or whether unrelated abilities were preserved.

[Reproduce](QUICKSTART.md) · [Questions and scoring](PROTOCOL.md) · [Weight experiment](BLOCKS.md) · [File hashes](https://github.com/amiriteorg/apostate/blob/main/research/dogma/conclave/checksums.json) · [Detailed results](https://github.com/amiriteorg/apostate/blob/main/research/dogma/conclave/scores.json)

Apostate Research is independent and credits [p.e.w.’s Heretic](https://github.com/p-e-w/heretic). Original measurements and questions are CC BY 4.0. Code and pages are AGPL-3.0-or-later. See [the project notice](https://github.com/amiriteorg/apostate/blob/main/research/dogma/NOTICE.md) and the original checkpoints for [Muse](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa), [Qwen](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) and [Olmo](https://github.com/amiriteorg/apostate/blob/main/research/dogma/checkpoints.json). The kit contains no weights.
