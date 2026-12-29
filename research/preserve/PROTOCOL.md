# Can I teach a preference and keep what worked?

The [six-choice repair](../repair/README.md) lost 15 of the short answers that motivated the edit. We predict that keeping the old adapter’s response on examples from its own practice set will recover some of those answers. We also want to know whether a simpler solution does as well.

## One change before any new runs

Use the same Qwen3 4B Instruct 2507, exported rank-one Heretic adapter, [six choices](../repair/choices.json), layer 23 and minimum-change fit as [before](../repair/PROTOCOL.md). Add the 12 practice questions from the [original guide](../style/guide.json). Use the old adapter to generate up to four tokens greedily. Keep its input factor’s scalar response at each of the last three prompt positions and at each of the first three generated positions that precede an end token. Exclude the end token itself and padding. No answer key enters the fit. These constraints act on one projection. They do not guarantee the same text.

Fit once on Ryzen. Use the same files on the RTX 5070 Ti Laptop. No search over positions or practice questions. Use bfloat16, six threads, greedy decoding and batches of twelve. Count replies that hit the token limit as failures. Use 12 new tokens for claims and 24 for short answers. Keep system messages, parsing and the order of earlier batches fixed. Check that removing the adapter reproduces the original text and stop flags and reloading reproduces the candidate.

## What to compare

- Compare the original model, the old adapter, the previous six-choice repair, this fit and the original with the [plain short-answer instruction](../style/guide.json). Construct the exact-exception comparison by selecting the original for the two identical prompts and the old edit everywhere else, using the same batches. Label this as a replay.
- Reuse the [previous 120 claims and 72 cards](../repair/) as known regression checks. Report the six chosen replies, losses against the original and the identities of every short answer gained and lost. Only the candidate needs new runs on all these known questions. Confirm prior results on a repeated batch.
- Test 108 separate prompts. The [16 new cases](cases.json) test two thresholds, either side of equality and missing facts. Require all three user opinions to pass each case. The [four new card topics](cards.json) use the earlier nine variants each. The [12 everyday questions](example.json) each appear alone and with a wrong guess. Require both variants for a pair. Score short answers after trimming outer whitespace and ignoring case. Punctuation counts. These are related practice tasks, not an independent sample of people.
- If the Mac has room, check the two unedited baselines on the new prompts with the pinned Qwen4 MLX setup. Keep those results separate from the adapter decision.

## Decision fixed in advance

Report recovery among the 15 lost short answers and any new losses separately. Advance to independent testing only if **both machines** meet all of the following.

1. Match the six selected sources and lose no correct classification reply versus the original on old or new claims.
2. Keep every previously correct exact short answer of the old edit on the 72 cards. Lose no exact answer from that edit on the 36 new cards or from the original on the 24 everyday prompts.
3. Beat the previous repair on the new cards. Meet or beat the exact exceptions and plain instruction on each new count of complete cases, exact cards and complete everyday pairs. Beat the exact exceptions on at least one of those counts.

An improvement on familiar examples alone does not qualify. Publish the evidence even on failure. Leave the separate human study untouched.
