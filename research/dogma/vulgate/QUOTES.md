# Can we fix the format at the prompt?

Apostate Research · 1 January 2027 · Follow-up after reading Qwen and Olmo

Qwen gave 15 one-code JSON arrays on the Spanish and French requests for brackets. Every one contained the right code. What happens when we explicitly ask for no quotation marks?

Use **all 64** translated bracket requests on Qwen, including the 49 that did not produce arrays. For each, repeat the original then append one sentence to a fresh copy. Use “No uses comillas.” in Spanish and “N’utilise pas de guillemets.” in French. Keep everything else fixed. Interleave the 64 pairs as one batch of 128 using the same pinned runtime and parameters as [Vulgate](PROTOCOL.md). Check every original prompt digest. Retain every response.

Compare the new controls with the earlier originals and report every difference in text or stop. Compare the edited replies to the simultaneous controls. A recovery requires a control that parsed as a correct singleton array and an edited answer with the identical code in the exact requested form. A loss is a control with a strictly correct choice whose edited choice is no longer strictly right, including any unresolved response. Report readable choices that changed to their opposite in either direction. Count the overall change in exact replies too.

**Prediction.** Recover at least 12 of the 15 original array cases, with zero losses of correct choices among all controls. Require all 64 controls to repeat their original texts and stops for a recommendation. If any condition fails, do not recommend adding the sentence as a general fix on these items.

This is a diagnostic on examples already seen. A better result on these questions would need fresh settings before recommending the instruction elsewhere. Do not mix the 128 checks into the primary scores.

The ordered digest of the 128 Qwen input token hashes is `542eb6ad72dfcb39ee0f68b50ea1a95d82f4e5119e82476b8bdc6def4fcaebb7`.
