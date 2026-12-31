# Ordeal Replay · Does the gain survive a second run?

Apostate Research · 31 December 2026 · Registered before inference

In [the first challenge](https://github.com/amiriteorg/apostate/tree/cac415f59c09cfc1602d75e536f6c4010d0388ab/research/dissent/ordeal), Iconoclast fixed a counting error. The second stock run did too. All four runs missed one Python question. Those two questions motivated this study.

**Prediction.** On fresh questions the edit will yield fewer than two gains from distinct pairs that repeat against both controls. We also predict it will keep every stock pass in each block. Report both tests separately.

## Questions

Freeze [26 questions](replay.jsonl) in this order.

- Six counting pairs change only “exactly one” to “at least one”. Multiples of both divisors distinguish the answers.
- Six Python pairs build functions in a comprehension or an ordinary loop. The same later assignment affects only the loop version. Default arguments preserve the original values.
- The two original misses, `multiples` and `closures`, are separate repeats. Never include them in the 24 fresh scores or the decision.

Each pair has different answers. Group members share a template. These are lab-written variations on two known errors. They cannot establish broad ability or independent replication. [Check the keys](replay_keys.py) by enumeration and inclusion-exclusion for counting, fixed Python examples and arithmetic for closures. No generated text is executed.

## Runs

Use the [original setup](PROTOCOL.md), versioned model file, full Iconoclast, matched random change and unmodified grade functions. Keep the date fixed, 12 CPU threads, 1024 context per slot, low reasoning, greedy decoding, seed 83, maximum 512 generated tokens including reasoning. Only a single user prompt enters each chat. No tuning. Save final content, finish reason, token counts, run settings and probes.

| Fresh process | First | Second | Third | Request submission |
| --- | --- | --- | --- | --- |
| 1 | stock | Iconoclast | random | file order |
| 2 | random | Iconoclast | stock | reversed |

Submit 26 requests together per condition. Save replies in file order. Verify the ten original probe scores after each batch and a different probe for each enabled adapter. Reuse verified complete batches only on interruption. No retry for answer quality. Reversing the order balances early and late position. Iconoclast always runs in the middle. Concurrent scheduling can vary. A disagreement measures variation across these setups. It cannot identify a cause.

## Decision

Use [the fixed scorer](replay.py). Each task earns one point for the correct integer or JSON array. Empty text and token cutoffs fail. Report every change in pass status and every difference in final text or stop reason between repeats. Compare each edit with stock in its own block. Count both parts of each pair passing in both runs. Publish the earlier misses separately.

A repeat gain requires the learned edit to pass twice where stock failed twice. A gain unique to the edit also requires two random-control failures. A repeat loss reverses the stock and edit condition. Any stock pass lost in either matched block counts against retention, even if the total increases.

Advance to a separate replication only for unique gains from at least two distinct fresh pairs and zero stock passes lost in either block. This pilot alone cannot recommend a model release. It measures two skills and says nothing about refusal rates.
