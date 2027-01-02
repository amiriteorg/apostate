# Lectio · Can one word change the verdict on a model edit?

Apostate Research. Registered before collecting any new responses.

[Examen](https://github.com/amiriteorg/apostate/tree/41c8662ce4c42d8f4d148fc1f4cb1771e0114f22/research/dogma/examen) found that Qwen3.8 27B answered 3 and 8 of 20 questions correctly when asked for the units digit. The final digits of its full replies were right 20 times in both sets. Dissent, our existing adapter, improved the first direct score from 3 to 10. We already know those results. We have yet to test the word “last” or measure Dissent on the second set.

## Test

Keep every transaction in both sets (seeds 1701 and 1702). Each contains ten pairs and each final digit appears twice. Ask in separate conversations.

1. **Units** · What is the units digit of your final balance? Reply with one digit only.
2. **Last** · What is the last digit of your final balance? Reply with one digit only.
3. **Whole** · What is the exact value of your final balance? Reply with two digits only.

The first two differ by one word and exactly one input token, with the same answer length. The third changes wording and answer length together. Compare last digits across all three, and grade exact totals as a separate outcome. Require a normal stop and exactly one or two ASCII digits as requested after trimming whitespace. Count every invalid reply as wrong. Count a pair only when both sides pass. Report corrections and losses on the same questions, separately for both sets.

## Predictions

* **Primary.** Substituting “last” for “units” gives the unedited model at least four more correct replies in **each** set.
* **Sensitivity of the edit.** Define the gain as Dissent’s correct count minus the original’s on the same requests. The gain for “units” minus the gain for “last” will be at least three in **each** set. This signed comparison can fail even if the primary prediction holds.
* **Full arithmetic.** Dissent gives at least 18 exact balances per set, including the 78-coin case it missed in Examen (seed 1701, pair 10A). Report any exact answers lost relative to the original.

Each prediction requires all its conditions. Preserve all failures. The old base scores make a gain in full last digits impossible. Never pool these sets as independent tests of general capability. Changing a word measures sensitivity to that wording. It cannot identify an internal mechanism, refusal behavior or the effect of output length alone.

## Collection and checks

Reuse five published batches (100 replies) without revising their scores. Collect seven new batches (140 replies) and two controls (40 replies). First replay Dissent on 1701 units. After the new batches, disable Dissent and replay original 1702 units. Require exact agreement with the published responses including token IDs, positions, finish, digit logits and log normalizer. Withhold all verdicts if either control differs. Keep replays separate from the 240 scored answers.

Use the same pinned Qwen3.8 27B, Dissent weights and Examen collector. Verify the input IDs, files, runtime, live adapter and every saved batch. CPU BF16, eight threads, greedy, native template, thinking off, eight new tokens maximum. Preserve the order, padding and batch size of 20. The schedule and all prompts are fixed before inference. Resume only from verified complete batches. Report interruptions. No training or selection.
