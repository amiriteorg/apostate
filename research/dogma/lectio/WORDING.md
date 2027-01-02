# Does Muse still name the winner when the sentence runs the other way?

Apostate Research · Lectio sample 116 · 2 January 2027 · Registered before inference

In [sample 114](REPEATED.md) Muse Ora named the winner on 23 of 24 questions with the winner’s result last. The winner also appeared first in that sentence. This test separates those two cues.

## One race, four prompts

Ask for second and fourth place in each of 12 new races from `pairs.panel(116)`. Use the integer instruction only. Every question has four versions. Here are the final facts for race 1, where the standings are 45, 25, 39, 20, 19.

| Last comparison | Standard | Reversed |
| --- | --- | --- |
| First and second | 45 beat 25. | 25 lost to 45. |
| Third and fourth | 39 beat 20. | 20 lost to 39. |

For a given row, only the last comparison changes wording. Reading down the standard column swaps comparisons two and four. In the reversed column the last comparison always uses “lost to” and the second always uses “beat”. The first and third comparisons stay fixed within each race. The question and correct answer stay fixed across all four versions. We vary the last sentence’s wording, bib order and length together. These data cannot isolate a single word or token.

Use all 96 requests in order. Within the four versions of each question we balance the position of each condition and which immediately precedes it, separately for second and fourth place. The ordered questions and keys in `ex.encode(wording.panel())` have SHA-256 `443a682ebce40c1018002397fc94d37381b7547d67873a0231837f2664f1c250`. No finish order repeats one from the races in samples 107–115.

## Predictions

Score each Muse Glimmer 1.5 30B build separately. A prediction transfers across builds only if both meet its threshold. These are descriptive checks on the same 12 races.

1. **Primary.** With “lost to”, ending on first and second place will produce at least six more winner replies out of 24 than ending on third and fourth. The winner now appears **second** in the last sentence when mentioned there.
2. **Repeat.** With “beat”, the same difference will be at least six. This repeats the direction and threshold of sample 114 with a fixed comparison for third and fourth.
3. **Specificity.** Count questions where the model gives the earlier finisher of the last comparison under **both** wordings. This count will be at least six higher for the winner than for the third-place runner.

Count a winner only for a normal stop with a valid plain integer equal to the winning bib. A winner is always wrong here. Report switches both ways, ties by race, changes between valid numbers, invalid replies and correct answers. For each last comparison, classify the pair of replies as the earlier finisher twice, later finisher twice, first mentioned twice, second mentioned twice, another pair of valid numbers, or invalid. A solved race requires both places correct under the same condition. Invalid replies earn no points. Withhold predictions on a build if any of its four conditions has fewer than 22 valid replies.

## Controls

Use the [sample 109 collector settings](PAIRS.md) on unedited Muse Ora 2.5bpw v2 and GSQ-RCO IQ3_S, with the files pinned in `pairs.WEIGHTS`. One slot, 14 CPU threads, llama.cpp b13845, the same low reasoning template and date, greedy decoding, generation seed 101 and 24 output tokens. After all requests on each build, repeat races 1 and 12 in reverse request order. Each build has 16 extra replies. These never enter the scores.

Reject a changed question, key, model, runtime, request order or replay input. Require matching rendered input hashes, token ID hashes and token counts across builds. Withhold all predictions if any replay differs or the two builds received different inputs. Compare answers across the two files descriptively. Their quantization recipes differ.
