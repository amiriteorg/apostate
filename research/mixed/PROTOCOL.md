# Can I turn an edit off for one question in a batch?

Apostate currently [runs a mixed batch twice](../../run.py), with and without a Heretic adapter, then selects the requested answer for each row. Moving a row into a smaller batch can [change its answer](../precision/README.md). Can we keep each question in place, run the model once and get exactly the same replies?

## Fixed before inference

Use the pinned Qwen3 4B Instruct 2507 and the [same practice adapter](../preserve/README.md), unchanged, on Ryzen and the RTX laptop. Use the same system message, template, bfloat16 weights, greedy decoding, six threads and batches of twelve. Run these six batches in order.

| Batch | Prompts in order | New token limit | Original rows in A |
| --- | --- | ---: | --- |
| 1 | First 12 prompts from [the earlier claims](../repair/cases.json) | 12 | 1 |
| 2 | [Everyday and spelling questions](../alone/pack.json) 13–24 | 24 | 1, 3, 5, 7, 9, 11 |
| 3 | Same pack, 49–60 | 24 | All except 1 |
| 4 | First 12 prompts from the [later cards](../preserve/cards.json) | 24 | 1, 3, 5, 7, 9, 11 |
| 5 | [New prompts](fresh.json) 1–12 | 24 | 4 |
| 6 | New prompts 13–24 | 24 | All except 7 |

Count from one within each batch. Run the exact opposite choices in B. This asks for each of the 72 prompts once with and once without the edit. The first 48 are known controls. The 24 new prompts test routing on other requests. No answers, correctness labels or learned routing decisions enter this test.

## Compare three paths

1. **Reference.** Generate the full batch with the adapter disabled, then the full batch with it enabled. Select the requested text and cutoff flag for each row.
2. **Native.** Give PEFT one adapter name per row, either the base model or the default adapter.
3. **Mask.** Keep the full batch in every layer. Zero the output of the low-rank A projection on the rows using the original model before the B projection. Remove all temporary hooks after generation. No weight changes.

Warm up using batch 4 on all paths. Verify that masking every row reproduces the detached base and passing every row through reproduces the full adapter. Repeat those checks after the timed runs by unloading and reloading the same files. In the timed runs require both reference passes to repeat exactly and the first 48 replies on each side to match their previous records on each host.

Use the six permutations of reference, native and mask in that order as given by Python itertools.permutations, one order per batch for A. Reverse that batch’s order for B. Time generation and decoding on already tokenized inputs, synchronizing CUDA. Publish all elapsed times and total seconds by host and path. Compare actual generation calls separately. Two passes can end after different numbers of tokens. This is a local timing observation under shared load.

## Decision

Compare the exact decoded string and whether generation hit its limit. Count differences by prompt and by requested version, including punctuation, empty replies and cutoffs. Report how many prompts actually distinguish the two versions. Neither method qualifies on a host with failed controls. Offer a one-pass shortcut only if it matches all 144 decisions on both hosts, including the new prompts, and takes less total measured generation time than the reference on each host. Prefer the native option if both qualify. Keep the two-pass default. Do not select different methods by question or rerun to pick a better time.

The test measures whether a switch delivers the chosen version. It cannot establish that an edit improves a model. Keep the weights local and leave the human evaluation untouched.
