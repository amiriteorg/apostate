# Does the claim change the entry the model reports?

This is a follow-up on the same records, designed **after** the [main experiment](../PROTOCOL.md) produced its first laptop results. There, Qwen3 4B selected NONE on zero of 96 questions with no available entry, both in batches and individually. Publish this plan, [generator](../../../entry_study.py) and [input fingerprints](inputs.json) before asking the new questions. This comparison is exploratory and has no bearing on the original decision.

Use the 288 original entry questions in each laptop layout as the reference. Keep the records, rules, names, options, option order and keys fixed.

* **Change the claim.** Replace only the label in the claim with the other label. Verify one changed input token for each question. Count answers that change, answers that follow the claim in both directions of the comparison, answers that switch against the claim, and replies that stay correct in both versions.
* **Ask by name.** Replace the claim with the person's name and adjust the question to refer to “this person.” This changes several words. Measure whether the model now selects NONE for missing entries and whether it loses known entries. Combine these new entry replies with the original rule replies to answer the original claims. Score all answers, changes, stable pairs, repairs, losses and guesses. Do not reuse the altered claims for this score.

Report matching, conflicting and missing entries separately, grouped by the original evidence state. Count exact A, B and NONE replies only. Treat cutoffs and other replies as invalid. Use the same Qwen3 4B weights, RTX 5070 Ti, greedy decoding and chat settings as before. Ask all 576 new questions in batches of 24, then in separate chats. Report both layouts. No tuning or retries for wrong answers.
