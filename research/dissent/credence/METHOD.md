# Credence · development plan

31 December 2026. Can a correction inside Qwen follow the evidence when the user changes the word for a missing answer? [Vigil](../vigil/README.md) transferred a correction by moving a vocabulary selector. Here we will keep one adapter loaded for both words. This is a local first-token experiment.

## Fit once

Use only the 84 plain [Scruple training prompts](../scruple/fit.jsonl) in published order. No NONE examples. Use the same frozen BF16 Qwen3.8 27B and tokenizer, no thinking, left padding in batches of 12. Verify the original full-vocabulary winners against Scruple. At the final prompt position in each of decoder blocks 60 and 63 (zero based), collect the input X of the feed-forward down projection and the residual stream H just after the block. The two sites test a correction both before and after the last full attention operation. Leave the vocabulary head untouched.

- Learn a row A by ridge regression from X to +1 for UNKNOWN and −1 for either supported answer. Use the dual solve in float64, no intercept, with penalty 0.01 times the mean diagonal of XXᵀ. Use all 84 records.
- For each of 24 matched questions, subtract the mean H of its two supported variants from H of the missing variant. Average those differences to obtain d. Exclude the 12 unpaired controls from this difference only.
- Set one rank-one LoRA per site. The update on an input x is (scale / 2) × d × (A x). Use float32 factors with alpha 1, dropout 0 and the unmerged base in BF16. It applies at every position. There is no vocabulary selector. Earlier prompt tokens can also affect the next decision.

## Choose a strength

Evaluate 0.25, 0.5 and 1 on the same [24 plain pilot prompts](../scruple/pilot.jsonl) as Scruple. Select the most correct first tokens, breaking ties by fewest lost correct answers, then smaller strength. Report stock even if it beats every edit. This selects an experimental candidate, never a deployment recommendation. Fix its bytes before evaluating fresh cases.

Cache the input to block 60 and the masks and positions from real forward passes. Replay blocks 60 through 63, final normalisation and the complete unmodified head. Require identical stock scores across the full vocabulary. Check against direct enabled and disabled runs as well. A changed winner outside the requested words is an error. Keep all mistakes. Fix the new cases, controls and thresholds in a separate protocol before looking at test results.

Use the same gate with a random output direction at each site as a control. Draw two independent standard Gaussian vectors in layer order with a PyTorch CPU generator seeded 78 in float64. Match the norm of the learned output vector per layer before rounding. This control tests the direction written into the residual stream. It keeps the learned input detector.

This study reuses development material from Apostate Research. It tests short decisions about fictional evidence. A broader factuality, capability or refusal claim would require different tests.
