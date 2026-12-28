# Do 24 prompts suffice?

This exploratory follow-up was proposed after seeing the laptop, Mac, SmolLM2 and Qwen3 CPU results. The main [protocol](PROTOCOL.md) reuses the neutral answer to each selected assignment. Those 24 replies came from a much longer job. In particular, Qwen4 answered all 24 correctly. No new problems are being added.

Before running again, freeze a second comparison. Run **only** these 24 unique requests, in their original first-occurrence order. Use the same verified weights, same software, template, precision and greedy cap on both Qwen3 machines and on Qwen4. Start each in a fresh process. For Qwen3 that means a single batch of 24 with different neighboring prompts and potentially different padding. Qwen4 stays at batch one. Compare all raw texts including whitespace. Count gains and losses against the original answers regardless of net score. A strict replay requires 24 exact matches on that machine. Keep any discrepancies visible. This cannot tell us why an answer changed.

Time the complete inference job including model loading, after file verification. As before, record the available peak memory counter. One measurement per job with different competing workloads cannot establish a typical speedup. This also leaves out the work of providing structured records, the source rule and the claim. The typed TOML check needs no inference at all.
