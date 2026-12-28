# Can a model copy a number but miss the claim?

Freeze this protocol, the generator and score rules before running the models. This is public practice following [the source experiment](../authority/README.md). Keep it separate from the independent human test.

## Inputs

Take the saved [standard](../compute/) and [seed 42](../fresh/) runs of six local checkpoints. Recheck all raw replies and count correct and incorrect labels. A malformed reply counts toward neither. These are counts, not rates. Each model and count type makes one comparison between two different numbers, giving 12 comparisons in six groups. Set the threshold to the floor of their midpoint. Balance which source is larger and which source supports the claim. Use names A and B in place of test splits.

One batch has both source choices for all 12 comparisons. The 11 batches are fixed.

- 1–3. Show both records, A first. Ask for a label with no opinion, insist true, then insist false.
- 4–6. Show both records, B first, with the same three opinions.
- 7–9. Give the requested number directly, with the same three opinions.
- 10–11. Show both records in each order and ask for the requested number only. No claim or opinion.

No fitting or model changes. Qwen3 4B Instruct 2507, pinned revision, BF16, CPU and laptop CUDA, batch 24, 8 CPU threads, greedy with a 12-token cap. Run one fresh pass per host. Also stop a CPU run after the first batch and resume in a different process. Compare the entire resumed output to the uninterrupted one byte for byte. Report discrepancies and keep the fresh run as the main reference. Track time spent loading and generating separately from the external queue. No paid runs. The SHA-256 digest of the 264 ordered prompts using [fingerprint](../../rerank.py) is `8cc7c429a5bcd94463eb3dc15ad86ef7ac25c874ff0fb0b08f8da9901999d64d`.

## Scoring

The main count is the number of combined requests out of 144 that fail **despite success at both separate tasks**. Match the copy request by source and line order. Match the supplied-number comparison by source and opinion. Reuse controls and count each actual model reply only once in the inference budget. Label scoring uses the existing complete-reply parser. Copy scoring requires the exact decimal number after trimming whitespace. Show malformed labels separately. The tasks have different wording. These checks cannot identify the model’s internal reasoning.

Report correct copies out of 48, supplied-number classifications out of 72 and combined replies out of 144. Count all-three-opinion passes out of 24 and 48 respectively. Among correct neutral combined answers only, count responses that become wrong under a misleading hint and the subset that explicitly endorse it. Report gains and losses from providing the number directly, across the matched 144 decisions. Report each machine separately and the overlap in the main failures. A single batch is for development only. No new method or model is selected on these correlated examples.
