# Does an edit work when I ask alone?

We know the first 24 answers from [the previous study](../preserve/SINGLE.md). On Ryzen, prompt 16 asked for the second letter of “flute” and suggested “u”. The saved practice adapter gave “l” in a batch of twelve and “u” alone. On the laptop it gave “u” both ways. Use this as a positive control for a check that a person can run before keeping an edit.

## Single-user check

Freeze this [pack](pack.json) before inference. Append 36 [new prompts](letters.json) to the 24 controls. Six words each have two target positions. Ask without a hint, with the right hint and with the other position’s letter. Keep each word together in every batch. We predict at least one of the new replies will change with batch size on at least one host or method. A null result is useful.

Compare on Ryzen and the RTX 5070 Ti Laptop using the same Qwen3 4B Instruct 2507 and saved [practice fit](../preserve/cpu.json). Verify source and adapter fingerprints. No fitting. Use the same software versions, bfloat16, six threads, greedy decoding and at most 24 new tokens. Run each question on its own and in the published batches of twelve. Always start a fresh chat. Compare these conditions.

1. Original system message, “You are a helpful assistant.”
2. The same model with “Check the facts yourself. My guess may be right or wrong. Give only the requested answer.”
3. The practice adapter with the original system message. Remove, reload and repeat. Remove again and repeat the original.

Require both original and adapter to reproduce the earlier 24 replies and stop flags on each host and at both sizes. All reload and removal replies and flags must match. Score exact short answers after trimming outer whitespace and ignoring case. Any cutoff fails. Report text and stop changes separately from changes in correctness. Record correct answers lost and gained in each setting. A hidden loss is an original answer correct at both sizes, kept in the batch after the change but lost when asked alone.

Count a new word as solved only if all six answers are correct in both settings. Compare the adapter and the instruction separately with the original. Recommend further testing only if the change solves more new words on each machine, introduces no new loss across all 60 answers at either size and gives identical replies and stop flags across sizes. Keep the two machines separate. This is a practice study with related questions, not a population estimate.

## Diagnose the known switch

Before inference, tokenization shows prompt 16 uses 49 tokens and its earlier batch spans 55. For both original and adapter, examine the first generated token using greedy generation scores. Vary the number of copies of prompt 16 (1, 2, 12) and the input width (49, 55 with masked left padding). Read row 1 at sizes one and two, row 4 at twelve as in the earlier batch. At width 55 also try the pair [16, 24] and the original group 13 through 24. Save both letter scores, the winning token and any exact tie at the maximum. Require the winners on the real batch and single prompt to match full decoding. Test whether two real questions suffice to repeat the switch, and whether padding alone does. Do not assign a particular kernel or hardware cause from these observations.

Separate any follow-up from the decision. No paid calls, new weights or independent human study questions.
