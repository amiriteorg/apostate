# Can the model use the name it just found?

The [last test](../links/README.md) left an ambiguity. When the model misses a claim about a person with two names, can it identify the person? Can it answer if the question uses the other name? Can two independent answers help without giving the model the key?

Publish this plan, [24 topics](cases.json), [questions](../../resolve.py), [token fingerprints](inputs.json) and [runner](../../resolve_study.py) before collecting replies. Use the original local Qwen3 4B Instruct 2507 checkpoint on Ryzen and the RTX 5070 Ti laptop. Run Qwen3 1.7B on Ryzen as an exploratory comparison. No fitted edits or tuning.

## Four fresh chats per record

Use 24 names and 24 topics outside the previous name tests and their practice set. Each topic has two pairs. For one pair, changing a single name in the identity statement must change the answer. For the other, both people have the same known label or both lack an entry. Each verdict batch has eight YES, eight NO and eight UNKNOWN keys.

1. Ask the claim with the alias.
2. Ask which of two names is the same person as the alias. Vary the order of the options across topics.
3. Ask the claim using the first name.
4. Ask the claim using the second name.

Use the same full record and a fresh context each time. Each replacement in the claim changes one token. Precompute both candidate replies so every record has a control for the unchosen name. The **two-step answer** selects the reply for the name the model chose. It may use only the two options, its name reply and the matching candidate reply. It never uses the identity key. Score the reply for the known correct name separately as a diagnostic.

Run every prompt in batches of 24 and again individually with exactly the same unpadded input IDs. Greedy bfloat16, six CPU threads, standard short-answer chat settings, 12 generated tokens and strict trimmed replies. Count a cutoff, invalid name or invalid verdict as a failure. No retries for wrong answers. Separate CPU workers may process opposite sides, keeping each batch intact. Retain every generated token through the stop.

## Scoring and decision

For each setup and mode, count exact identities, direct verdicts, supplied-name verdicts, two-step verdicts and cases where both the identity and the two-step verdict are right. Report correct final answers with wrong identities. Split direct errors by whether the identity probe and supplied-name verdict were correct. List gains, losses and new definite answers on unknowns. Score a pair only when both verdicts match their keys. Report changes between batch and single replies by token ID.

Recommend the two-step method as a default for this task only if **all four 4B runs** improve the number of fully correct change pairs over direct, preserve all correct individual verdicts and same-answer pairs, introduce no new invalid verdict or guess on unknowns, and never get the final result right with a wrong name. Require at least one change pair repaired in common across all four runs. Report 1.7B separately.

These are behavioral tests. The name question offers two options, and supplying a name changes the wording. The probes cannot tell us what the model inferred internally. The four 4B measurements use one checkpoint. Do not count them as independent samples.
