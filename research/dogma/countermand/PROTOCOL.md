# Countermand

Apostate Research · 1 January 2027

[Mandate](https://apostate.sh/research/dogma/mandate/) found that Qwen3 8B named the right decision maker on every backup question, then said CLOUD eight times when asked for a setting with the agreement first. We know the original answers. Can changing one part of the network at one position improve how it applies that agreement on new topics? Can a short instruction do as well?

## Discovery

Use the original Qwen3 8B checkpoint and tokenizer at b968826d9c46dd6066d109eabc6255188de91218 with the Mandate BF16 CPU runtime, non-thinking template and greedy decoding. Reproduce the 128 setting prompts in their previous order and compare all replies to the published run. Use only the 64 Early questions to select an intervention.

For the final input token only, multiply the output of one attention or feed-forward (MLP) branch by zero or two before adding it back into the residual stream. Test all 36 zero-based transformer blocks. This gives 144 changes. Do not change the embedding, earlier token positions, checkpoint files or subsequent generation steps. Changes to the last token's state can propagate through later blocks and cached states.

For the screen, reuse the keys and values of the unchanged prompt prefix. Check a replay with no intervention against a full forward pass. Require the same highest-scoring token on at least 62 of 64 rows. Report any mismatch and the largest change to the two code logits. Repeat the unmodified replay after the screen and require exact restoration. Report every candidate, including the opposite multiplier at the chosen site.

Count a pair only when switching authority gives the correct **first token** for both settings. Compare the highest-scoring token across the entire vocabulary to each target code's first token. Check that the two codes start differently. Select the intervention with the most complete pairs, then the most individual hits, then the largest mean logit margin of the target over the alternative. Break ties by lower block, attention before MLP, then zero before two. Freeze this choice before evaluating the new settings. No further tuning. A first token can start many strings. Only the complete answers below can establish an improvement.

## Confirmation

[design.py](design.py) fixes the questions and order. Generate all three batches with and without the selected change. Use full prompt passes and the same 12-token cap, native stops and exact uppercase code rule as in Mandate. Require an exact string after trimming surrounding whitespace and a normal stop. Count all failures. For pairs require two correct replies when the decision maker switches. For controls require the printed answer exactly, with the same whitespace and stop rules.

1. **Backup check.** Predict at least two of four complete Early backup pairs after the change. This is an example used in discovery. Report both original positions across all eight topics as well.
2. **New settings.** Eight new subjects with new codes, two speaking orders, two assignments of codes and both authorities give 32 pairs. Use the same agreement-first template as Mandate. Predict at least four more complete pairs after intervention on the plain prompts. Report gains and losses separately. Hold out these subjects from selection, including their first-token scores.
3. **Preservation.** Use 32 direct code copies and 32 arithmetic, case and minimum questions. Require at least 60 of 64 identical normally stopped answers and at most one correct answer lost. The intervention passes only if it meets both the new-setting and preservation thresholds. These controls cover short outputs only.
4. **Cheaper alternative.** Repeat every new question with the same two short sentences asking the model to find the decision maker and copy that party's code. Predict that stock with this instruction will match or beat the selected change without it, measured in complete pairs. Report the combination too.

After removing the hook, check for unchanged stock output. Report a failed prediction even if another layer, scoring rule or wording could rescue it. One run per condition describes this checkpoint on these authored questions. A localized intervention can change the result without identifying a unique cause or revealing training intent. No application settings change.
