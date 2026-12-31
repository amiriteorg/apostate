# Inquest · Full timing replay

The [20-call trial](CACHE.md) met the threshold for a longer run. It took 33.10 seconds against 94.56 with the same 20 replies and stop flags. The extra peak was about 0.36 GiB. See [the recorded trial](swa.jsonl).

**Decision before the next run.** Test the full sequence from a fresh engine with the same settings as the trial. Preserve the order, the warm-up and all 160 prompts. The first 20 requests give the engine the same context and repeat the trial. Report the other 140 requests separately. They cover the seven topics we have yet to replay with the full cache.

Recommend the cache for repeating this workload only if all three conditions hold.

- Every reply string and stop flag matches the original across all 160 calls.
- Total request time falls by at least 20% for the whole run and for the remaining seven topics separately.
- The engine’s peak resident memory stays within 10% of the original run.

If the conditions hold, offer the new rate as a separate estimate. Keep the original estimate available. Costs exclude startup and warm-up. These are sequential runs on a shared host. A change in background load could affect the difference. This timing replay adds zero observations to the model comparison.
