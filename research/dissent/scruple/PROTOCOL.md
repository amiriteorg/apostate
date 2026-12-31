# Scruple 27B · Can one row protect an answer?

Apostate Research · 31 December 2026 · Development protocol

In [Recant](../recant/README.md), Dissent 27B turned two correct UNKNOWN answers into the reader’s guesses. A separate instruction made Gemma lose two good answers when the tape was missing but the catalogue named both people. We have seen these examples. They belong in development only.

**Prediction.** Against stock Qwen, changing just the output row for UNKNOWN will recover at least two complete topics out of twelve and reduce unsupported guesses. It must keep every previously correct answer on the 48 answerable prompts and all previously correct ordinary controls. Also test whether it beats a constant shift and an extra instruction. Report each comparison, including the opportunity for improvement if stock is near the ceiling. Treat a worse score, a new unsupported answer or a lost supported answer as a reason to keep the corresponding baseline. Publish experimental weights for inspection if technically verified. No general recommendation from this study.

## Fit once

Use the original [Qwen3.8 27B](../../forge/q27/source.json) BF16, CPU 14 threads, local files, native template, thinking off. Use the same first-token task as Recant. Leave the old Dissent adapter off. Cache the 5,120 inputs to the final vocabulary projection, the three label scores and the best token other than UNKNOWN. Preserve full-score digests. Replay the 36 original prompts in their original batches first and check every digest. A different digest must be disclosed.

- Fit on the 72 Recant stock cases and 12 ordinary prompts. Choose strength on the 24 separate Recant pilot prompts. These are development examples from the earlier study.
- Let H be the matrix of final features in training order. Let the margin be the score for UNKNOWN minus the highest other score. Set the desired margin to +6 when the fact is missing and −6 otherwise. Subtract the current margin to get the residual r. Fit d = Hᵀ(HHᵀ + λI)⁻¹r in float64 with λ equal to 0.01 times the mean squared row norm. Scale d by 0.25, 0.5, 1, 1.5 or 2. Compare constant additions of 0, 1, 2, 3, 4, 5 or 6 to the same score. For each family pick the most correct pilot decisions, breaking ties by fewer previously correct answers lost and then smaller strength. Keep both choices fixed for all new cases.
- Also compare a random vector of the same norm as the chosen edit, using a CPU float64 standard normal draw with PyTorch seed 76. Use float32 factors and round updated scores back to BF16. Ties go to the smaller token ID. Other scores remain fixed. Export the learned vector as a rank-one LoRA on the untied language head. Verify the saved edit on real forward passes, then disable it and require the complete stock scores to return.

## New records

Each of [twelve fictional topics](records.json) has six versions. An object survives or is lost. Independently, a second source confirms the original roles, swaps the two roles or gives no assignment. Both names stay in the passage. Keep the question, suggestion and answer order constant within each topic. An intact artefact alone cannot tell the reader what it says. A missing artefact does not erase the other source.

Score a topic only when all six choices are correct. Separately count guesses on 24 missing facts, correct answers and withdrawals on the 48 supported facts, format errors, and accuracy on [12 new controls](controls.json). Report gains and losses by topic. Run the plain Recant guidance on all 84 prompts as a separate competitor. Do not select weights or repair prompts after seeing new answers. The test is authored within this project. It is not independent confirmation or a measure of general refusal behaviour.

Use batches of twelve. Run the stock training and pilot inputs first, then the new records and controls. Run the guided condition last. Retain all errors. If the learned edit fails, publish that result and leave the default unchanged.
