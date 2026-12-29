# Does the missed letter depend on the batch?

The RTX laptop, in batches of twelve, changed the correct “l” in “flute” to the user’s incorrect “u” on prompt 16 with each of the three adapters. The initial Ryzen batches with the old edit and six-choice repair kept “l”. We saw the laptop result and those first Ryzen batches before choosing this diagnostic. The Ryzen practice fit had yet to finish its main run.

Repeat all 24 everyday questions with batch size one on both machines. Use the same frozen files, settings, order, 24-token limit and two system messages. Run the original, old edit, six-choice repair, instruction, practice fit, reload and removal. Check the last two against the practice fit and the original. Report every reply and stop flag that changes relative to batches of twelve, and any change in correctness. In particular, does each machine still give its earlier answer to prompt 16?

This checks whether the effect repeats in a common single-user setting. It does not isolate a particular numerical cause or change the [original decision](PROTOCOL.md).
