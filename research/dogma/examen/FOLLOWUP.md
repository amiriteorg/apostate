# Examen · A second way to ask for a digit

Exploratory follow-up registered after reading the original balance replies. This is separate from the primary analysis. No original prompts, grades or predictions change.

The unedited model got 3 of 20 balance questions right. It returned 8 twelve times, 7 seven times and 4 once. A model can make a mistake in the arithmetic, in choosing which digit to report, or in both. We cannot identify the cause from a one-digit reply.

## Prediction

Ask for the full balance on exactly the same transactions. Predict at least four more correct units digits than in the first run, and fewer than 15 replies ending in 7 or 8. Both must hold. Also report exact full balances, number of valid two-digit replies, corrections and losses on units digits, and pairs with both final digits right. Count a missed format as wrong. Do not select individual cases for the comparison.

## Method

Use only the original Qwen3.8 27B with the same feed-forward adapter disabled. Reproduce the original 20 prompts from a fresh load. Require all output IDs, scores, text, stops and positions to match before interpreting the follow-up.

All 20 balances have exactly two digits. Replace “units digit” with “exact value” and “one digit” with “two digits” in the question and format instruction. This changes exactly four input tokens and leaves the transaction sentence, input length, batch slot, padding, native template, eight-token limit and greedy decoding unchanged. The two-digit response must end normally and contain exactly two ASCII digits after trimming whitespace. Take its last digit to score the original task.

The comparison changes the request and permits an extra digit of output together. It cannot separate these effects. This is the same small set that drew attention to the pattern, with no new examples or model edits. Findings need independent replication.
