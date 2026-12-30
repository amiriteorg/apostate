# Can we remove an answer-order effect?

Register the [records](cases.json), [program](../../order_study.py), [model and prompt hashes](inputs.json) and token IDs for [Qwen3 4B Instruct 2507](q4-inputs.json) and [SmolLM2 1.7B Instruct](smol-inputs.json) before fitting or collecting replies.

## Replication

The [earlier study](../reversal/README.md) suggested that when a row belongs to someone else, Qwen3 answers “Does this row belong to this person?” more accurately when YES comes first. The correct answer in this subset is always NO.

Keep the question template, row rotation and alias rule. Use 24 fresh topics and 24 fresh names, each name one token after a space on both tokenizers. Per topic there are two versions of the record, two names and two rows. Ask about each fact four ways. Switch “this” to “another” and offer either YES or NO first. The 768 prompts have equal numbers of YES and NO keys. Use the same [exact scoring rules](../reversal/PROTOCOL.md) and 12-token limit. The models tokenize YES differently, so score the whole generated reply through the stop token. Failed or truncated replies count against accuracy.

* For the six nonmatching facts per topic, count correct “this” replies in each option order. Count topics favoring each order and ties. The direction repeats on a run if YES first wins on at least 13 of 24 topics. Require both Qwen3 devices for a Qwen3 replication. Require SmolLM2 as well for a cross-family result.
* Also report how often all four answers are correct or wrong, the counts of unconditional YES and NO, and changes with order. Count a flip only between two valid replies.

## Removable edit

Use only the earlier study for fitting. Take the four combinations of row and question word, once per option order, on each old topic. Alternate which name is used and alternate record version every two topics. This gives 96 pairs, 192 prompts, no target answers. Fit one vector per checkpoint on Ryzen.

Take the last prompt token after final normalization, immediately before the output head. Compute the two means in float32. Let u be the unit vector in the direction of their difference and c the midpoint projected onto u. Save u and c, then load the file before testing. For each new chat, change the vector h at the first next-token prediction only. Later decoding is untouched.

1. **Original** uses the unmodified model.
2. **Sham** subtracts (h · u − c) times u rotated by one coordinate, matching the size of the change before rounding.
3. **Projection** subtracts (h · u − c) times u.
4. **Restored** removes the hook and repeats the original run.

Use one fixed strength and location. No search or refitting after viewing results. Run in greedy bfloat16 batches of 24 with the [pinned checkpoints](../../checkpoints.json) on Ryzen. Replay the same Qwen3 file on the RTX 5070 Ti laptop. Save each generated token sequence, including the stop token when present. Require exact recovery of the original token IDs within each run. Report any hardware differences separately. Processing the same topics again does not enlarge the sample.

## Decision

Count fully correct facts out of 192 as the primary edit outcome. Show gains and losses by fact ID and the individual replies that changed. Check 24 simple sums in both option orders and 24 second-word copies, separately from the main questions.

Keep the edit on a run only if it meets every condition.

* More fully correct facts than both original and sham, with no originally perfect facts lost.
* Fewer option flips than the original across both question words, no drop in total correct replies and no new invalid replies.
* No originally correct arithmetic or copying reply lost.
* All 840 restored replies match the original token IDs.

Require both devices and at least one shared newly perfect fact for a Qwen3 recommendation. Claim success across families only if SmolLM2 also passes. Publish the outcomes even on rejection. These are short, synthetic tasks with a shared template. This study cannot measure general reasoning or rule out side effects on other tasks.
