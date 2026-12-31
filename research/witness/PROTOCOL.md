# Witness 01 · Is the phrase enough?

Apostate Research · 31 December 2026 · Development protocol

**Prediction.** On new articles a learned readout from a small reranker will solve at least eleven more whole records than the same reranker with a tuned yes/no threshold. We expect fewer cases of accepting an offered answer to a subtly different question. An answer being in the text is never sufficient here.

## Data

Use the original [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) train and development files with the hashes and selection in [data.py](data.py). Keep the first matching triple per paragraph after fixed ordering. The original answer must match a plausible answer for a question marked impossible, including the character offset. Require unanimous answer strings on the answerable items. Select a different span from a different question in the same paragraph. Exclude overlapping answer strings. [The manifest](cases.jsonl) fixes every ID before inference.

1. Accept the annotated answer to its own question.
2. Keep the answer. Reject it for the unanswerable question.
3. Keep the original question. Reject the answer from another question.

The third label is an assumption and can be wrong. Report the first two as a separate paired check. Nobody reviews or removes examples in response to results. The original articles, questions and answer spans were public before this study and could occur in pretraining.

Use 192 training articles for fitting and 32 others for choosing settings, four paragraphs each. Use all 218 eligible development paragraphs from 28 further articles for the final test. All three rows must pass for a complete record. Report supported answers accepted, each kind of false acceptance and paired gains and losses.

## Fixed comparisons

Use the exact base, template, CPU BF16 and batch order in [base.json](base.json), [witness.py](witness.py) and [encode.py](encode.py). No gradients through Qwen. Retain the final token after normalization. For the stock score subtract the no logit from the yes logit. Compute those two projections in BF16 and the difference in float32. Report zero and the best tuned threshold, scanning upward from below the minimum through each distinct tuning margin. Accept strictly above the threshold.

Fit one 1,024-component vector by ridge regression without an intercept on hidden states divided by 100. Use float64 to solve, then cast the vector to BF16. For targets use +1 on supported and minus a common penalty on both negatives. Try regularization strengths 0.003, 0.03, 0.3, 3 and 30 in order, and for each strength try penalties 0.25, 0.5, 0.75, 1, 1.5, 2 and 3. Use opposite rows for unsupported and supported, a zero threshold and the same projection precision as stock. Select both methods on the tuning articles by whole records, then total correct, then supported answers accepted, then first tried.

## Decision

For a recommendation on this task, require at least 11 more complete records than the tuned control, at most four fewer supported answers accepted and no increase in either false acceptance count. Also require a positive lower bound on the paired difference in complete-record rate. Resample 28 whole articles with replacement 10,000 times using Python Random(74), keeping all rows together. Use the 2.5 and 97.5 percentiles of the pooled rate differences. Report a miss as a research result and keep the weights available for inspection. No production claim.

A separate comparison will use unedited Gemma 4 31B BF16 on a small fixed subset. Freeze that subset and prompts before reading test scores. It cannot change the fitted weights or the decision. A rejected candidate by itself gives no evidence that the model would refuse to discuss a topic.
