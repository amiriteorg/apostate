# Witness · The hearing

Eight fictional public records, each with two questions. Test both candidates on each question. Every candidate occurs in the document. Each is right once and wrong once. A record passes only when all four decisions are right. The cases include a prediction contradicted by a vote, an editorial correction and a merger that went the opposite way to the plan.

**Prediction.** Giving Gemma the extra instruction in [hearing.py](hearing.py) will recover at least two complete records without losing a correct acceptance. Report a ceiling if the plain prompt exceeds six. Use the same frozen Witness head and two Qwen controls as in the main study. No further fitting. Keep the two evaluations separate.

**Independent subset.** Also run the same prompts on three checks for each of six passages from the SQuAD development split. We chose the articles and read the cases before scoring. Take the shortest eligible paragraph per article, with ties in manifest order. These comparisons are exploratory. Use the same triple rule as the main study. Report explicit refusals separately if encountered. Neither classification label counts as a refusal.

Use the [Dissent loader](../dissent/gemma/engine.py) and [original Google BF16 checkpoint](../dissent/gemma/pin.json). CPU, 14 threads, greedy, thinking off. Run plain then guided. For each, one batch of 18 external questions and two batches of 16 on the original records. Allow five new tokens. Accept only YES or NO ignoring surrounding whitespace and case, with a natural stop. All other replies fail. No regeneration based on scores. The extra instruction reuses the sentence about memory from [Dissent](../dissent/gemma/instruction.txt) and adds a relationship check. No argument is requested.

Run Witness and its controls on the original records in batches of 16. The external comparison uses the already computed rows from the main study. Keep all cases in the report, including any noisy or debatable labels.
