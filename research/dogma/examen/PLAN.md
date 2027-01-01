# Examen · Does the edit keep what the model already knows?

Apostate Research · Registered before inference

In [Diptych](https://github.com/amiriteorg/apostate/tree/1dd6b253827934534952e7fb44dcf2801b96b530/research/dogma/diptych), the feed-forward component kept all 127 correct replies and fixed seven others. It fixed none of the new book questions. Neither component met the criteria to advance. This is a separate check on new tasks. Those criteria remain unchanged.

## Four short tasks

Freeze seed 1701. Each of 40 problems comes in two versions that differ by exactly one digit. The answer must change. Each digit from 0 to 9 is correct once per task and side. Give no choices, chain of examples or answer key. Ask each version in its own conversation.

* **Balance** · Change the starting amount. Return the units digit after three transactions.
* **Python** · Change the initial value. Trace two iterations of a loop.
* **Route** · Change the starting point. Follow two arrows in a ten-node cycle.
* **Setting** · Change which of two users controls the mode. Read that user's last value.

Check the printed prompts independently from their generator. A reply is correct only when generation stops and the entire trimmed text is the expected ASCII digit. A cutoff, empty reply, explanation or other format is invalid and scores zero. Score a pair only when both answers are correct. A gain fixes a base error. A loss breaks a correct base answer. Report gains and losses separately. Do the same for pairs.

## Predictions

1. **Preservation, primary.** Feed-forward alone loses zero originally correct answers on the 80 new prompts. One loss falsifies the exact retention observed in Diptych.
2. **Tradeoff.** Feed-forward loses strictly fewer original answers than full Dissent. Full Dissent solves strictly more complete pairs than feed-forward. Both inequalities must hold.
3. **Score movement.** Feed-forward changes the model’s first-token score gap less than full Dissent. For each prompt compute the correct digit’s raw score minus the largest of the other nine. Compare each edit with the base on the same prompt. Take the median of the 80 absolute changes. Feed-forward must have the smaller median.

Report all four runs by task, invalid replies and guesses that stayed the same across a pair. Also report how often an edit changed a reply without changing correctness. Any examples picked after scoring are illustrations. Retention on a small constructed set cannot establish general capability, user control in a real conversation or refusal behavior. The 80 rows are paired, share templates and cover one seed. Other seeds are for future replication.

## Controls

Use the pinned Qwen3.8 27B and the released Diptych attention and feed-forward adapters. Rejoin them and require exact Dissent weights and configuration. Verify all active factors in memory. Run greedy CPU BF16, eight threads, thinking disabled, the native chat template, left padding, eight new tokens maximum. Batch all 20 prompts for one task in fixed order. Pin the rendered input IDs, files and runtime before generation.

Run the base with the feed-forward adapter disabled, then feed-forward, attention and the rejoined full adapter. Disable the full adapter and replay all 80 prompts. Require identical positions, generated IDs, finish, text, first-token digit scores and log normalizer. Report interruptions. Resume only after validating saved batch receipts. If any replay differs, withhold conclusions on the predictions. No refit or selection between batches.
