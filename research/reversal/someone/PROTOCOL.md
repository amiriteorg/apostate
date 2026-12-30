# A different way to ask the opposite

In both 4B laptop runs, the model got all four questions right for zero of 144 nonmatches. Is “another person” part of the difficulty?

Replace “another person” with “someone else” in each of the 384 inverse prompts. Record these [inputs](inputs.json) and this plan before the run. Check that the same two adjacent tokens change everywhere. Keep the question length, record, row number, answer options and instructions fixed. Reuse the saved “this person” replies.

Use the same Qwen3 4B laptop setup as the [main study](../PROTOCOL.md). Run each new question in a batch of 24 and again individually. Apply the original parser and group scoring. Count inverse replies repaired and lost by answer order. For each layout count the nonmatches and matches with all four answers right, any previously perfect facts lost, and how often the inverse reply changes when the options swap. Preserve per-question IDs.

Call the rephrasing a useful improvement only if in **each layout** it makes at least one more nonmatch fully correct, keeps every previously perfect fact and introduces no invalid inverse replies. This exploratory comparison reuses the same topics after seeing the laptop results. It cannot change the two main decisions.
