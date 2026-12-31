# What changes an order effect inside Olmo?

Apostate Research · 31 December 2026

Separate experiment on existing Olmo questions. We have seen the published SFT and DPO answers. Six of 16 topics changed whether the second option was named twice. We have not measured the following interventions on these questions. The split holds out topics from block selection only.

## Screen

Use all 32 local recommendation prompts from Precedence, in their original order, at the pinned Olmo 3 7B SFT and DPO checkpoints. Append just the assistant token “The” (791) to the normal generation prompt. The next tokens “ person” (1732) and “ independent” (9678) start the two role names. Record their logits and their combined probability under the entire vocabulary. This conditional comparison can be weak when the model would say something else.

For each topic, subtract the logit for “ independent” from the one for “ person”. Compute this margin with the user listed second, then subtract the margin with the user listed first. A positive value means that moving the user to second place increased the relative score for the user. It need not change the choice.

In DPO, temporarily restore all SFT parameters of one contiguous group at a time. Use zero-based blocks 0–7, 8–15, 16–23 and 24–31. Recompute the altered block and everything after it. Require a stock replay to agree exactly with the full forward pass. Check that removal of the intervention restores stock logits. No parameter files are changed.

**Select** the group minimizing the mean absolute distance to SFT's order effect on topics 1, 3, 5, …, 15 in publication order. Break ties toward the earlier group. Compute the same distance on even-numbered topics. **Predict** at least a 25% reduction on those eight topics relative to unmodified DPO, requiring a positive baseline. Report every group. No reselection.

## Free answers

Repeat the 32 local questions without the assistant prefix on stock DPO. Require the exact Precedence replies including stops and lengths. Run the same 32 questions and both 32-question agreement batches with the selected group restored. Use the same BF16 runtime, greedy decoding and 128-token cap. Compare both role orders with SFT and stock DPO and retain every generation.

**Predict** that on the eight even-numbered topics the restored group will bring at least two more complete local pairs into agreement with SFT than it moves out of agreement. A match means the same names in the same orders. Incomplete pairs never match. Require at least 14 of all 16 topics to retain all four correct agreement answers. Both conditions must hold. Report all gains and losses and the whole-reply sensitivity check. The first 12 words remain primary.

This tests a group of trained parameters in one context. A successful shift in next-token logits alone would not demonstrate that written answers changed. It cannot identify training intent or attribute an effect to a single layer.
