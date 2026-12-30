# Is the word NONE part of the problem?

After adding [“Do not explain”](../brief/PROTOCOL.md), Qwen3 4B on the laptop chose a row for all 48 missing people in each layout when it saw just the names. The presence question offers NO, and the direct question offers UNKNOWN. Both are one-token words in these prompts and as standalone replies.

In the 96 names-only questions with the extra sentence, replace NONE with NO or UNKNOWN. Leave both numbered choices intact. Compare each new prompt with its original token IDs before collecting replies. Freeze the [inputs](inputs.json) and this plan first. Use the same laptop, weights, chat and 12-token limit. Ask 192 prompts in batches of 24 and again individually.

Accept only 1, 2 or the exact missing word offered in that chat after trimming. Score every cutoff as invalid. Use the saved NONE replies as the control. For each option count correct present and missing rows, invented and missed entries, wrong numbers and invalid replies. Identify individual gains and losses against the control. A useful change must recover some absences and preserve every correct real source in both layouts. Report both alternatives regardless of outcome.

This is an exploratory test on the same records. It cannot change the [main decision](../PROTOCOL.md) or separate what a word means from how often the model has seen it.
