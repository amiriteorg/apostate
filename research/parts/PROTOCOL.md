# Can the model put two answers together?

On the [last set](../neutral/README.md) neither 4B run got a single NO case right. The model had to read a code, evaluate two possible values and combine those judgments. Which simpler questions does it get right?

## Fix the test before generation

Take [18 new claims](claims.json), six each about thresholds, parity and intervals. A note lists three pairs of numbers. One pair proves the claim (YES), one rules it out (NO), and one leaves it open (UNKNOWN). Each family uses every assignment to A, B and C once. For half the mixed pairs in each family the first value supports the claim. Use each of the 54 pairs in five independent chats.

| View | Fact for claim 1, pair A |
| --- | --- |
| First | The poster shows 4 ships. |
| Second | The poster shows 5 ships. |
| Pair | The poster shows 4 or 5 ships. |
| Reverse | The poster shows 5 or 4 ships. |
| Code | List all three options, select code A and state the fact using N. |

The claim is “The poster shows more than 5 ships.” Both 4 and 5 contradict it. All five answers should be NO. The first four questions never mention a letter. The code changes length and presentation, so any difference there could include effects of the extra text.

Keep the neutral opinion sentence and three choices in every view. Ask for one word with a limit of 12 new tokens. The previous study requested an explanation. Make comparisons within this test. Never feed an earlier reply or the key back into the model.

## Runs

Use unmodified local Qwen3 4B Instruct 2507 on Ryzen and the RTX laptop and Qwen3 1.7B on Ryzen. Use greedy decoding, bfloat16, six CPU threads and batches of 18 in [runner order](../../parts_study.py). Pin [all input IDs](inputs.json) by digest. No adapter or training.

Run all A, B, C passes in the order above. Each row keeps its claim. Repeat all 15 passes with mixed neighbours in three groups of equal input width and mask. Group the six singles, six direct and reversed pairs, and three codes separately. Within each group, repeat j uses original (row + j) modulo group size, counting from zero. Keep every generated token through the stop or cutoff. Resume only from matching saved batches. Disclose mismatches and withhold a clean comparison on any affected setup.

## Primary question

Accept only a complete reply equal to uppercase YES, NO or UNKNOWN after stripping outer whitespace. Cutoffs, extra text and missing replies earn no credit. Keep them separate from a wrong verdict. UNKNOWN on a single is a wrong verdict. Keep every question in overall accuracy.

1. For the direct pair, distinguish correct, wrong and unscored. Within each, count how often both singles were right, at least one was wrong, or either was unscored. Missing evidence takes precedence.
2. **Count direct wrong verdicts despite two correct singles.** Within those, list cases still wrong under reversal, cases fixed by reversal and missing reversals. Also show the full breakdown for the 18 NO cases.
3. For a strict repeat across 4B machines require both token checks to pass and the same question with the same two correct singles and identical wrong direct and reverse labels across machines. The two orders can differ from one another. Check those exact events separately on 1.7B. Report affected claims as well as pairs. Two machines running one checkpoint do not double the sample.

## Practical checks

- Compare pair against reverse and against code. Count flips between usable labels, correct answers gained or lost and failures to return a label.
- Try a fixed two-call rule without consulting the key. If both singles say YES, return YES. If both say NO, return NO. Opposite binary answers give UNKNOWN. Otherwise abstain and give no credit. Separate correct combined answers produced by two wrong singles. Report gains and losses against the direct pair, by key and grouped by claim. Count unpadded input tokens for one versus two calls, excluding repeats.
- This is a descriptive check of a small constructed set. A correct answer can come from guessing. Differences between prompts cannot identify an internal mechanism. Keep the existing default and publish failures.
