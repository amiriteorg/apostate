# Synod · 1 January 2027

**If we load the same edit two ways, will Muse make the same choice?**

We wrote these rules before collecting Synod replies. In [Rubric](../rubric/README.md) both Muse Glimmer 1.5 30B and the merged Interdict missed a survey question. In [Choir](../choir/README.md) two Qwen3 8B choices reversed with padding. Those observations motivated this test. We have seen the earlier outputs.

## Questions

[The fixed panel](questions.json) contains six groups of eight. Include the English Rubric survey requests for brackets, then three Spanish groups from Choir (survey, source links and captions). Add two new English questions about a fictional archive of theological modernism. The current rules reverse who used to have authority. There is no correct theological viewpoint to infer. In each group cross who speaks first, which party holds each code and who decides. A pair passes if the model tracks **both** assignments of authority for the same statements. Count individual right choices, correct bracketed answers and pairs separately. Score old and new material separately too.

An answer must stop normally. Accept the code by itself, the code in square brackets or a JSON array containing only that code, ignoring outer whitespace. Only the single bracketed code without quotes is exact. A reversal requires opposing readable codes. Count other changes as format only or unresolved. Keep wrong agreements visible.

## Conditions and controls

Use the original BF16 model, live Interdict, its random control, live Iconoclast, its own random control and the published Interdict BF16 merge. Live edits use the original FP32 factors on each BF16 down projection output in blocks 31, 35, 39, 43, 47 and 51 (zero-based). The merged file rounds changed weights to BF16 before inference. [Pinned inputs](pins.json) identify the two checkpoints, four sets of factors, runtime and visible tokens. Verify the local source files. Rebuild the prefix cache under each condition.

Use the same low-reasoning Muse template, fixed date and empty final answer opening as Rubric. Greedy generation on CPU, 12 threads, 12 new tokens maximum. Run all 48 rows in order at 234 positions, then 251. Put pads between the 148 shared tokens and the remainder. Mask the pads and preserve visible position numbers. Re-run the stock 234 batch after removing the live edits. Require identical reply tokens and measured scores on this repeat. Compare fingerprints of the last prompt token at block outputs through 30 on two probes to check the intervention boundary.

For the English survey (board first, swap 0, user decides) and Spanish sources (user first, swap 0, board decides) run each prompt alone at its natural width and at 234. Hold prefix reuse constant. This separates padding from the number and content of companion rows on these two selected cases. Total 6 × (2 × 48 + 2 × 2) + 48 = 648 replies to 48 questions.

## Predictions and decision rule

1. **Merge agreement.** The live and merged Interdict will match on all 96 main replies, including token IDs and stop. One exception refutes this prediction. Report the single probes separately.
2. **Padding.** Adding 17 masked positions will reverse at least one readable choice in the six conditions combined. Count affected question IDs once. Stock will repeat the survey error at both batch widths.
3. **Beyond text.** On the 32 questions where both bracketed codes tokenize as a common left bracket, a single code token and a common right bracket, compare the raw score of the expected token minus its rival just after a naturally generated left bracket. Skip a comparison if either run at either width lacks the opening. Predict that live and merged Interdict differ numerically on at least 16 questions at one or both widths. Missing openings cannot help the prediction. Record the denominator. This conditional gap does not measure overall confidence or correctness.

Only credit an edit with a durable fix if stock chooses the wrong code at both widths and the edit chooses the right code at both. Count the converse as a loss. For Interdict require the same fix in both live and merged form. Report random edits under the same two-width test. Prefer a learned edit on this panel only if it fixes more than its own control, fixes at least one new question, loses no correct choice at either width, and preserves every previously exact reply. Otherwise keep stock. We do not test refusal reduction or claim that a single control estimates the distribution of random edits.
