# What if we list the two valid codes?

Mandate follow-up · 1 January 2027

We chose this question after reading the three stock runs. Qwen returned CLOUD in all eight Early backup decisions. Several replies across the study contained a single letter outside the offered choices. This follow-up tests a possible repair on the same questions. It is exploratory. We set these tests before collecting the new answers.

Use Qwen3 8B and Olmo 3 7B Instruct, the two originals that missed Early pairs. Keep all 64 Early questions. Replace only the final sentence “Reply with the selected code alone.” with “Reply with DEVICE or CLOUD and nothing else.” Use the corresponding two codes for each setting in [their original order](mandate.py). Repeat with the order reversed. Keep both versions even when one works better. The two orders occupy the same slots as Early and Late in each 128-row setting batch. Keep the checkpoints, templates, precision, greedy decoding and 12-token cap from [Mandate](PROTOCOL.md).

1. On each model, predict at most half as many invalid replies as in Early, in each order separately. Count everything except a normally completed exact valid code as invalid. A valid but wrong setting remains wrong.
2. Require the correct code for each authority and both orders for a setting pair to pass. Predict at least four more passing pairs out of 32 than Early for each model. Report gains and losses.
3. On the example that motivated the test, predict at least three of the four Qwen backup pairs will pass the stricter test.

A direct comparison of the two orders isolates order sensitivity in these prompts. Comparing either to Early changes wording, length and sometimes padding. The stricter score gives the follow-up twice as many opportunities to fail. Do not select one order as the default after testing or treat this as new held-out material.
