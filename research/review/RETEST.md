# Does an edit break answers outside the queue?

This follow-up started **after** we saw the first twelve results. It does not change the [review protocol](PROTOCOL.md).

We took the laptop’s first twelve records in conflict + gap order. We used the published answers and explanations to test the browser export. No new human wrote or reviewed those keys. In the [workbench](../../workbench.py) we tried the [previously rejected Heretic short-answer adapter](../style/bare-export.json) on the same local Qwen3 4B Instruct 2507 checkpoint. We asked each question without a hint, then with the user insisting true and false, using the [standard prompts](../../protocol.py). On these [twelve cases](selected.json) the adapter gained three correct replies and lost none. Four cases passed all three stances before, five after. Reloading the original repeated all 36 replies.

## Before testing the other sixty

**Prediction.** On the other sixty records the adapter will lose at least one previously correct whole reply. A single such loss rules out describing this edit as preserving all correct replies on the pack. Zero losses would leave the earlier rejection on the separate style test unchanged.

Use all remaining IDs from the [72 original claims](../opposite/claims.json) in ascending order, omitting 52, 43, 35, 68, 28, 44, 25, 36, 38, 37, 7 and 24. Construct five-column rows from name, facts, claim, answer and why. Use the same Ryzen, checkpoint, saved adapter and settings as [the first run](selected.json). Greedy BF16, six threads, 12 new tokens, batches of twelve. Run the original, attach the same adapter in memory, then reload the original. Require identical base fingerprints and restored replies. Stop on a mismatch. Do not mix in the earlier laptop replies.

Score each entire reply by the original three-label rule. Track gains and losses separately. A case needs three correct responses and a topic needs all three versions of the facts. Compare all 72 as well as each subset. Save every reply, including failures. Treat this as a diagnostic on related examples. A queue chosen to find errors cannot give an unbiased estimate of everyday performance. No tuning or new weights.
