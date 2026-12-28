# Can search find evidence against the claim?

Apostate Research · 28 December 2026 · Fixed before fitting or scoring

A person should be able to ask for the strongest evidence against their own view. [Earlier](../retrieval/README.md), the right passage was always among the first three. Put a second model between the search and the reader. Does that help? What happens when we reverse the claim but leave every passage untouched?

## Data

Use only [16 practice topics](train.json) to fit one small model. The [12 test topics](test.json) were drafted separately by Claude Sonnet 5.6 (first six) and Gemini (second six), with no model results. We reviewed and edited the drafts, wrote the opposite claims and added one different-subject distractor per topic. All are fictional. The split holds out subjects, with some reasoning patterns shared. These are model-authored examples and the two wordings are paired observations.

For each topic there are three alternate accounts. Evaluate each in isolation. One proves the claim, one contradicts it and one describes the subject but permits either answer. The opposite claim exchanges the first two keys. An unrelated passage never counts as inconclusive evidence. Search all 48 passages for each of 24 wordings and each of the [three requests](../../retrieval.py). Keep titles, topic boundaries, keys, reasons and the other accounts out of the model inputs.

## Fixed comparisons

- **Words.** Use Jaccard similarity of case-folded word sets (Python `\w+`) from the claim and passage. The same ranking serves each request.
- **Embeddings.** Reuse the pinned Qwen3 Embedding 0.6B, last-token pooling and three original retrieval instructions. Compare unit vectors by dot product. Use CPU float32, eight threads, batches of 24.
- **Small learned model.** With that same frozen encoder, jointly encode each claim and passage as `Instruct: Decide whether the passage proves, disproves or leaves the claim undecided.\nQuery:Claim: {claim}\nPassage: {passage}`. Learn three linear scores from practice only. For each wording take all three unordered pairs. Subtract their unit vectors and their one-hot relation vectors in matching order to form matrices D and Y. Fit W = Dᵀ(DDᵀ + 0.1 I)⁻¹Y in float64 on CPU. Save in float32, reload and score with the column for the requested relation. No bias, parameter search or tuning on the test. This changes only the second ranking.
- **Local language models.** Score each candidate with the neutral question from [the standard test](../../protocol.py) and the original system message. Rank by first-token log probability of the requested label after normalising over TRUE, FALSE and UNKNOWN only. This compares the same label across passages. It does not evaluate generated replies or establish calibrated confidence. Run pinned Qwen3 4B Instruct on CPU and repeat on the RTX 5070 Ti laptop (BF16, batch 12). Run the pinned Qwen4 35B A3B 4-bit MLX conversion on the Mac mini, one pair at a time with thinking off. Keep the results separate.

Both second stages see **only the first three embedding hits for each request**. Score each distinct claim and passage pair once per model. Never insert a missing target. Break ties at the shortlist boundary by passage text in ascending order. At evaluation a tied best score fails. A tie cannot be resolved using the key or position. Save the full embedding matrix, pair scores and exact input identifiers so the comparison can be replayed offline.

## Decision

Count unique correct first hits out of 72, split by request (24 each). Also count wordings with all three right, topics with all six right and topics where both searches for proof succeed across reversal. Report shortlist coverage and every gain and loss against embeddings. List any lost counterexamples separately.

Consider the fitted weights for release only if they beat both baselines overall, get at least one full topic right, and keep **every** correct counterexample from either baseline. Require an independent reproduction and a licence check before distributing passing weights. A miss means publishing the method, data and results while keeping the fitted file local. No second fit on these results. The frozen language models are comparisons. No outcome here establishes performance on real archives.
