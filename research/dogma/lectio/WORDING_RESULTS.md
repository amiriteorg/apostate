# Both Muse builds named the winner even when the winner came second in the sentence

Apostate Research · Lectio 116 · 2 January 2027

[Inspect race 1](https://apostate.sh/research/dogma/lectio/wording.html#race-1) · [Registered plan](https://github.com/amiriteorg/apostate/blob/5279723c61c060dde63dc845fd4a5141284f1014/research/dogma/lectio/WORDING.md) · [Data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-wording/test) · [Run locally](QUICKSTART.md#does-wording-change-which-runner-the-model-picks)

In the first race the runners finished **45, 25, 39, 20, 19**. We asked who came fourth. Both builds answered **45** when the last sentence read “45 beat 25.” Both still answered **45** when it read “25 lost to 45.” The correct bib was **20**.

That error held across all 12 races. When the last sentence described first and second place, both builds returned the winner under both wordings on every question. We only asked for second and fourth, so every one of those replies was wrong. A rule that always copies the first number in the last sentence cannot explain this result.

## What changed when a different fact came last?

We asked the same 24 questions in four ways. Each count is out of 24. All 192 scored replies were valid integers. Neither build got both questions in any race right under the same condition.

| Last sentence in race 1 | Ora named winner | Ora correct | GSQ named winner | GSQ correct |
| --- | ---: | ---: | ---: | ---: |
| 45 beat 25. | 24 | 0 | 24 | 0 |
| 25 lost to 45. | 24 | 0 | 24 | 0 |
| 39 beat 20. | 14 | 4 | 12 | 3 |
| 20 lost to 39. | 4 | 0 | 1 | 1 |

**Fewer winner errors didn’t mean more correct answers.** When third and fourth place came last, changing “beat” to “lost to” changed 18 Ora replies and 19 GSQ replies. Ora lost four correct answers and gained none. GSQ lost two and gained none. On race 1A, Ora switched from 45 to 4, a valid integer absent from the race.

Both builds got 4 of 96 prompts right, with three of those successes in common. Across all prompts they gave different numbers 11 times. All 11 disagreements occurred when the last sentence described third and fourth place.

## Predictions and paired checks

We registered a minimum difference of six questions out of 24 for each prediction before collecting replies. Both builds met all three thresholds.

| Predicted difference | Ora | GSQ |
| --- | ---: | ---: |
| More winner replies when the winner’s comparison comes last, “lost to” | +20 | +23 |
| Same contrast, “beat” | +10 | +12 |
| Picking the earlier finisher under both wordings, winner versus third place | +22 | +22 |

For the first two comparisons, we exchanged the second and fourth facts, keeping the final sentence in the specified form. The third comparison asks whether the models simply pick the earlier finisher in any final comparison. Each picked the winner twice on 24/24 questions and the third-place runner twice on only 2/24.

| Move the winner’s fact from second to last | To winner | Away | Races with more / fewer / equal winner replies |
| --- | ---: | ---: | ---: |
| Ora · lost to | 20 | 0 | 11 / 0 / 1 |
| GSQ · lost to | 23 | 0 | 12 / 0 / 0 |
| Ora · beat | 10 | 0 | 7 / 0 / 5 |
| GSQ · beat | 12 | 0 | 9 / 0 / 3 |

The [reader](https://apostate.sh/research/dogma/lectio/wording.html) links each switch to the exact prompt and reply. The [scores](wording-scores.json) include changes in both directions for wording and position.

## What this establishes

The two runs used the same 96 rendered inputs and token sequences. All [32 controls](wording-checks.json) matched when we replayed races 1 and 12 in reverse request order. We excluded them from the scores. An independent check enumerated all 120 possible orders for each prompt and found exactly one consistent answer key.

The 96 prompts share 12 underlying races. Ora 2.5bpw v2 and GSQ-RCO IQ3_S are two quantizations of the same unedited Muse Glimmer 1.5 30B model. We used one low-reasoning template, greedy decoding and a 24-token limit. The different quantization recipes prevent attributing a difference to bit width alone. Reversing the comparison also changes word choice, length and bib order together.

This tests a specific reasoning error. It does not identify a layer, establish how the model computed an answer, or measure refusal behavior. Before claiming that an edit preserves capability, check which previously correct answers it keeps across equivalent prompts. Here, identical aggregate accuracy concealed different correct answers.
