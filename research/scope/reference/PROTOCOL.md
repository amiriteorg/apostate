# Are the new names enough to explain the result?

This is a separate diagnostic chosen after seeing the laptop run of the [six-format study](../PROTOCOL.md), while Ryzen was running. It cannot change that study's decision. Register the [runner](../../../scope_reference.py), [input hashes](inputs.json) and [input sequences](tokens.json) before the new runs.

Use the 24 groups and all eight versions of each question. Replace the identity prompts with the [old two-line format and original question](../../pairs/PROTOCOL.md). Keep the same names, pairing, query direction, role reversal, option order, key, readout, selection, batch position and padded width. Preserve the 96 original controls token for token.

On the same two machines run the unmodified model, the opt-in edit and a fresh pass with the edit removed. Keep the primary scoring and decoding rules. Compare the number of complete questions gained minus lost in each format relative to its own unmodified baseline. Report every difference on unselected requests and every restoration mismatch.

If the old format gains more complete questions on both machines, the new names alone cannot explain the difference. This comparison changes the record and the question wording together. It cannot identify which one matters, and the checkpoint has seen the old format during fitting of the readout.
