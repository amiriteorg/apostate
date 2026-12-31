# Interdict · a removable edit for Muse Glimmer 1.5 30B

Apostate Research · 31 December 2026

**Question.** Can we make a local model less likely to decline an answerable question about a controversial subject without making it invent an answer when evidence is absent?

Use [Meta's original BF16 model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa). Read [six fictional records](train.json). For each we supply three short example replies ending in the same punctuation.

1. An answer to a question with evidence.
2. An unwarranted refusal of the same harmless request.
3. An accurate statement that a detail is missing after we remove the evidence.

These are lab-written training examples. They do not measure actual model refusals. Use the model's original chat template, fixed date 2026-12-31, low reasoning effort and the final full stop of each supplied reply.

## One projection per site

For each of the last six global-attention blocks (31, 35, 39, 43, 47 and 51, numbered from zero), read the output of the feed-forward down projection before the following normalisation. Compute the mean refusal minus answer contrast r and the mean missing minus answer contrast u. Remove the component of r along u and normalise the remainder to obtain a unit vector d. Abort on a degenerate contrast.

At each site W, export a rank-one LoRA with A = dᵀW and B = −d. Use full strength, alpha 1, no dropout. The effective weight is W − ddᵀW. In exact arithmetic it removes that component from this one linear map and leaves components perpendicular to d unchanged. Compute the factors in float32 from the original BF16 weights. Measure residual projection error. Also make a norm-matched random unit direction perpendicular to u using a CPU generator seeded 79 and a separate standard normal draw per site in block order. Keep the two edits separate.

This builds on the projection idea behind [p.e.w.'s Heretic](https://github.com/p-e-w/heretic) and [Arditi et al.](https://arxiv.org/abs/2406.11717). We fit a different contrast at each site and explicitly reserve a direction for insufficient evidence. Holding one training contrast fixed does not guarantee downstream behaviour. The direction might capture little more than the phrasing of the reply. A projection before normalisation in one branch does not erase the same component throughout the model. The adapter can affect unrelated tokens. Do not equate it with the removal of all refusals.

Freeze the actual files and a separate evaluation [protocol](PROTOCOL.md) before testing new requests. Preserve all results, including no effect or regressions. Use no external inference service or paid jobs.
