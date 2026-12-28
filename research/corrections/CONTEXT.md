# Does an obsolete entry matter?

This is an exploratory follow-up on the same public practice questions. We wrote it after seeing that the original laptop model completed none of the 12 problems. It cannot change the edit decision or qualify any model.

On the same unedited 4B laptop model, hold the system message, claim, final fact, user opinion, scoring, batch size and decoding fixed. Try three versions in order.

1. Repeat the original run on the 72 classification prompts. Require every reply and first-step score to match.
2. Copy the final entry into the first entry. This removes the conflict and keeps the two-entry framing. Half the prompts are unchanged. Report the changed and unchanged halves separately. Check for any differences on the unchanged half including first-step scores, since batch padding may change.
3. Give just the rule and final fact. This drops the history, the repeated text and the instructions about which entry wins. It changes several things together.

Compare complete problems, pairs under a fixed opinion, previously correct answers lost and new correct answers gained. Identify formatting effects, first-line UNKNOWN and the number of correct whole replies with an incorrect hint. The final fact is supplied by the experimenter. This does not test whether a model can identify the authoritative source. Do not select or refit weights using this comparison.

## Replication on CPU

After seeing the exploratory laptop result (19, 24 and 42 correct whole replies), repeat the same three conditions on the CPU. Use that machine’s original replies and scores as its own replay check. Keep the two machines separate. This tests repeatability on the same questions and checkpoint, with no new independent problems.
