# Hide the other row

In the [first laptop run](../PROTOCOL.md), separate checks accepted 107 of 144 nonmatching rows in individual chats and 108 in batches. Can the model reject more of them if it sees only the row under review?

Delete the other numbered line from each check. Retain the original number, rule, question, name and reply instruction. Confirm a contiguous deletion of exactly four input tokens in all 192 calls before collecting answers. There are 144 distinct prompts. The 48 checks of the untouched owner repeat verbatim across the two records. Keep them in their original batch positions. Flag any different generated IDs across these repeats.

Use the same Qwen3 4B laptop setup, groups of 24 and individual chats, with the original 12-token limit. Freeze this plan and [input fingerprints](inputs.json) first. Reuse the saved two-row checks as the control. Score with the same decision table and the original labels. Compare false matches, lost true matches, invalid checks, conflicts, matched pairs by name and claims gained and lost. Save the original reply IDs and both scores.

Call hiding the other row an improvement in the row checks only if **both** layouts have fewer false matches, keep every correct positive check and add no invalid checks. Report whether the number of matched pairs actually improves under each name. The original source and verdict decisions stay fixed. These topics were chosen before the main run and reused for this exploratory follow-up. Removing a line changes the length and position of the text as well as the information available.
