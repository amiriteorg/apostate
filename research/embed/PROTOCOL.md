# Can a small embedding distinguish a title from the evidence you asked for?

A book about an event has a box number. You asked for a shelf number. Finding the right title can still leave you with the wrong answer.

We wrote [invented catalog records](records.py) with English titles, four numeric fields and questions in English and Simplified Chinese. Numbers are artificial identifiers. They are distinct within one title. Nothing here claims a historical fact. The two wordings and four fields per title are dependent. We wrote the Chinese translations without independent review.

## Embed

Keep the three collections separate. Fit on 72 titles (288 records, 576 queries). Calibrate on 12 other titles (48 records, 96 queries). Test on 24 further titles (96 records, 192 queries). The question wording changes at each split. Query across every record in the split, including three near misses per title. Choose the top cosine score and break ties in file order.

Freeze [Qwen3 Embedding 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3). Use its own query instruction, plain passages, left padding, last-token pooling and normalized float32 vectors. Compare all 1,024 dimensions, the normalized first 128 coordinates and one new 128-dimensional projection shared by queries and documents. Fit only that bias-free matrix with normalized outputs, seed 69, 40 full-batch AdamW steps, learning rate 0.002, weight decay 0.01 and cross entropy over all 288 documents at temperature 0.05. Every incorrect record is a negative. No model selection or refit from the test split.

For each method, calibrate a single minimum similarity on development data. Require the exact record to win and be accepted, then remove it and require rejection of the best remaining record. Try the observed first and second scores and a reject-all threshold. Accept scores at or above the threshold. Maximize the number of questions satisfying both conditions, breaking ties in favor of the higher threshold. Report retrieval alone, each half, both together, language counts and gains and losses. Recommend the new head for this task only if its paired count exceeds both alternatives and its first-place count is at least as high as the full encoder in each language. With 24 titles this is a pilot. Keep the scope of any recommendation narrow.

## Free and Forge

Use [these 48 English prompts](../forge/challenge.json) separately from search. Each title gets one question with the correct note and one with the next field instead. The expected output is the printed number or UNKNOWN. The same field and wrong-field order is repeated across groups of four titles. Give the generator a fixed note to isolate the reading step. This is not a test of the full retrieval and generation pipeline.

Use the 4B edit from [Free](../free/README.md) as a reproduction case. For Qwen3 8B, use the same calibration pairs, catalog development cases, six candidates, selection procedure and non-thinking template. No fitting on these 24 titles. Some subjects overlap calibration, including the first four, so the titles are not independent of our earlier work. Freeze the chosen edit before scoring.

Compare original, original with the printed extra instruction prepended and separated by a blank line, zero update, one random unit direction (PyTorch CPU seed 69, same strength), fitted adapter and disabled adapter. Use greedy BF16, CPU, batches of 24 and at most 12 generated tokens. Score the exact trimmed response only if generation stops. A title succeeds if both replies pass. Report regressions even if the total improves. Also check a separately saved merged BF16 model for agreement, without using it to select an edit.

Require more paired hits than the original, instruction and random direction, no loss of originally correct replies, and token-exact original outputs for the zero and disabled controls before recommending a new edit here. Publish experimental weights and failures regardless. Replay the earlier 48 catalog cases as a secondary check. Optional laptop and Mac comparisons use the same fixed prompts as separate hardware checks. Never pool different checkpoints or precision settings.
