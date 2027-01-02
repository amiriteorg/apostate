# Examen · New transactions

We saw 3 of 20 correct final digits when asked directly and 20 of 20 when reading the final digit of a full balance in the [exploratory check](FOLLOWUP.md). The full balances themselves were correct on 19 of 20. This registration follows that result and precedes generation on the new transactions.

Use the next seed, 1702, and all 20 balance prompts from it. Check that no transaction repeats one from 1701. The ten pairs use the same template. Each final digit occurs exactly twice. No model selection, tuning, retries for poor answers or changes to the earlier tests.

**Prediction.** Asking for both digits will give at least four more correct final digits than asking for one, and fewer than 15 two-digit replies will end in 7 or 8. Both must hold. Count only complete two-digit ASCII numbers, after trimming whitespace, for the full request. Use the original one-digit rule on the direct request. Invalid replies score zero. Report both validity counts, exact balances, corrections, losses, repeated endings and complete pairs separately.

Reload the same frozen Qwen3.8 27B checkpoint and disable the same feed-forward adapter. Keep the CPU BF16 runtime, batch positions, eight-token limit and native template. **Reverse the order.** Request full balances first, then ask for the final digits in fresh conversations. Each prompt changes four input tokens. Verify the two receipts, every grade and the input positions. The two formats change wording and output length together. These new transactions test repeatability on one template. Transfer to other tasks and checkpoints remains open.
