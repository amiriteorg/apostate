# Can we halve the index and improve search on questions written by researchers?

Freeze these rules after collecting metadata and starting the frozen backbone, before fitting any candidate or scoring retrieval. The [first study](../paper/README.md) already reported the December keyword scores. Those queries are a regression check. The new primary test uses author-written questions.

## Training and selection

Keep [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e) frozen with the same search and document prefixes, normalized mean pooling, CPU float32 and no generative judge. Use a single public Daily Papers response for each day from June through November 2026. Take the first three keyword phrases when available. Skip duplicate IDs, titles and queries in date and ID order. Keep the December list separate. Remove exact title or query matches to the author test after case folding and removing non-alphanumeric characters.

* **Fit** on 4,344 earlier pairs. The training JSONL hash is `e8abfecf40408993fd6185a6aa90a346256dc6b81c418a3917ef17d2b61d3a10`.
* **Select** by highest mean reciprocal rank on 444 December 1–22 queries among titles from that period. Break ties in candidate order. A query has one known source.
* **Refit** the chosen configuration from scratch on all 4,788 pairs. Use no December 23–30 or LitSearch performance in selection. Keep the first study's December snapshot with SHA-256 `9408deb09311d17173ed267e21aaf88522424af81fcc18c4977cdc8a48227c24`.

Subtract separate query and document means. Fit one shared 256 × 768 matrix. Try the first 256 coordinates, then the top 256 principal directions of the sums of normalized centered pairs, then those directions scaled by eigenvalues to the power −0.25. For the first start try 1, 4 and 12 updates. For each learned start try 0, 1, 4 and 12. Use symmetric full-batch contrastive loss, temperature 0.045 and AdamW with learning rate 0.0004 and weight decay 0.01.

Select using the actual signed 8-bit projection and signed 8-bit vectors. For each row divide by its maximum absolute value, multiply by 127 and round to nearest. Keep a scale per projection row. Cosine scoring cancels the scale of each vector. Store 256 bytes per title, excluding shared headers and original texts.

## Independent questions

Use only `manual_acl` and `manual_iclr` from [LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch/tree/9573fb284a1026c998df47024b888a163f0f0e25), described by [Ajith et al.](https://aclanthology.org/2024.emnlp-main.840/). Preserve all 246 questions, their gold IDs and their original row numbers. Search the 57,423 nonempty titles in `corpus_clean`. Collapse whitespace, take the first 192 characters and order by numeric corpus ID. Break ties in that order. Search titles only. This differs from a full-document benchmark.

* Give credit at the best rank of any relevant ID. Two questions have no retrievable target title. Score those as misses with reciprocal rank zero.
* Separately report the 194 questions with a retrievable target and no three consecutive words shared with any target title. Match Unicode alphanumeric words after case folding. Publish row numbers and ranks so the source can stay with its authors.
* The ordered question hash is `ac11b29180e8daa7cbd5dd34b1f2b5f46e508f14b6d8d11a8b92e159cdfbc879`. The ordered document hash is `d7d56e5ad43e413a81840195434eeccdad9bfa7e2c54addc0e26fa1e06aa7468`. Both use compact JSON with ASCII escaping.

## Decision

Count top-1, top-5, top-10 and mean reciprocal rank. Give every changed first-place outcome against Paper-128, including losses. Compare with the full 768 numbers, untrained first 256, centered first 256, original Paper-128, and the same new projection before quantizing. Both 256-coordinate baselines use int8 vectors. Report the 128 held-out December keyword queries among all 992 titles separately.

Call the compact result an improvement on the author test only if it places more papers first than both Paper-128 and the centered 256 baseline, with at least as many top-10 hits as both. Otherwise describe the tradeoff. Report the observed counts even if inconclusive. The comparison changes the projection, precision and amount of training data together. It cannot attribute any improvement to training volume alone.
