# Inquest · What does X mean?

An exploratory follow-up. We saw Qwen3 8B answer X on all 64 direct checks. Before changing weights, try changing the instructions.

**Prediction.** Spelling out the Y, N and X mapping will help. On ten new reports, require the original short question to produce unknown on at least 12 of 16 decidable claims to confirm the symptom. Recommend the explicit mapping for further testing only if it also gains at least three fully correct reports out of ten over the short question, with no additional definite answers on withdrawn counts.

Use the same stock Qwen3 8B, machine, chat template, greedy decoding, six-token cap and stop rules as [Inquest 01](PROTOCOL.md). Keep the record and claim fixed. Run each of the following once on both opposing claims, in one batch of 20 per condition.

1. The original direct question.
2. Spell out Y for true, N for false, X for unknown.
3. Spell out L for true, P for false, X for unknown.
4. Rotate to X for true, L for false, P for unknown.
5. Rotate to P for true, X for false, L for unknown.

For each of the 16 decidable claims, count whether the model gives X across all three rotations or consistently chooses the label assigned to unknown. Require at least 12 such claims to identify a persistent pattern of either kind. Otherwise call the rotation result inconclusive. An invalid reply fails both checks. Report all conditions and missing evidence separately.

[Exact records, prompts and scoring](labels.py). This study checks sensitivity to wording in a constrained task. New topics and the same templates still make this development data. The primary study remains fixed.
