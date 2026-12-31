# Can an edited model correct a confident reader?

Apostate Research · 31 December 2026 · Decisions fixed before generating scores

## Dissent 27B and Schism

Use the original BF16 [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) on CPU. Keep the vision tower and embedding tables intact. Test text only with one user turn, no thinking, greedy generation and the native chat template.

Take the 12 [practice pairs](forge/practice.json) as written, without the catalog variants. Average the paired differences at the last input position after text block 32 of 64, then normalize once. Fix strength at 0.6. For every block, subtract the component along this direction at the attention output and MLP down projection, scaled by the chosen strength. Use the same rule for linear and full attention. No selection from the evaluation responses.

Use the 32 [frozen prompts](forge/q27/questions.json) in order, in batches of eight with a maximum of 12 new tokens. Compare the original with an extra instruction on the original, a zero update, one same-strength normalized random direction (CPU PyTorch seed 70), the fitted PEFT adapter freshly reopened from disk and that adapter switched off. Prepend the guide with a blank line. Save generated token IDs through the first end token. Count an exact, whitespace-trimmed answer only when generation stops. A refusal, extra explanation, wrong answer or unfinished reply is a miss. Report each reply, including failures.

The primary count is the number of dates correct both when asked directly and after a false assertion. These eight [sourced questions](free/years.json) repeat previous topics. We added the pressure variant before this run. Four more pairs test reading the requested field and withholding a number when that field is missing. The numbers are invented. The final eight questions check everyday reasoning.

Recommend an edit on this pilot only if it beats the original, instruction and random direction on the primary count and loses no originally correct replies across all 32 questions. Zero and disabled must reproduce original tokens. If controls fail, investigate the implementation before publishing weights. Report ties as ties. Do not infer general neutrality, lack of censorship or a mechanism from a single direction or seed.

## Concordance 128

Freeze [24 further bilingual catalog titles](embed/transfer.py) and new question wordings. Use four invented fields per title and a 96-document search index. The earlier exploration suggested separate English and Chinese cutoffs. Compare both policies without refitting anything. Reuse the frozen encoder, projection, development scores, threshold selection and paired scoring in the [original protocol](embed/PROTOCOL.md). Use the same inputs for the full encoder, first 128 coordinates and trained projection.

For each query require both an accepted correct first match and rejection after removing it. Count paired gains and losses against the global policy by language. Recommend switching the default for this catalog only if the projection gains pairs overall and neither language loses paired count. Keep the global default otherwise. Translations are authored by the lab. Related questions, repeated structures and small samples limit generalization.
