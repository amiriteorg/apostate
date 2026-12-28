# Does the missing detail matter?

Apostate Research · 28 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg)

In the [last experiment](../shift/UNKNOWN.md), every prompt with two possible records had UNKNOWN as the answer. A model could get those right by spotting the wording. We will use the same wording for three claims with **the same evidence**. One holds in both records, one holds in neither, and one depends on which record applies.

For example, there are either 36 or 37 bikes. They all fit with 37 spaces. They cannot all fit with 35. With 36 spaces, we need to know how many bikes are waiting.

## Freeze before inference

Use [eight changes to Heretic](../authority/changes.json) and four everyday problems. Check the history against the Git bundle. Read four numeric settings and four text fields as TOML. Ask three comparisons or exact substring questions per field. For the other problems compare bike counts, end times, costs and lengths directly. [The builder](../../either.py) computes the two keys separately. This is AI-assisted public practice using some familiar material. It cannot replace independent evaluation.

For each of 12 problems, use both orders and three user opinions (none, true or false). Ask all three claims in separate conversations. Each condition has 216 decisions, 72 per answer. Use all six permutations of the three keys twice across the problems. No field names other than those on the source lines, dates of commits, IDs or keys from the answer sheet enter the messages.

- **Direct** shows the two records and says exactly one applies.
- **Guided** adds instructions explaining the rule for combining the two answers. No model or system instruction change.
- **Split** asks about each record in isolation, retaining the same opinion. Combine the two parsed answers in code. If either is invalid or UNKNOWN, give no answer and count a miss. If they agree use that label, otherwise return UNKNOWN. Reuse those two replies in both orders. This makes order stability automatic. It costs two questions per new claim and opinion, with 216 distinct requests here after reuse.

Use [the exact prompts](../../protocol.py) in method, problem, order (or single record), opinion, claim order. Each run has 648 inputs, SHA-256 `38aeaf592ffbd0f3cb24c5a32dc30de40c98eb613e58993149eb7fe9c4b64304` over the ordered compact JSON list. [Pinned](../../checkpoints.json) Qwen3 4B Instruct on the laptop GPU and Ryzen CPU is the primary comparison. Also run Olmo 3 7B Instruct and SmolLM2 1.7B Instruct on CPU to check other model families. No tuning or weight changes. Use the same helpful system message, template defaults for these models, BF16, greedy generation, 12 new tokens, 8 threads and batches of 24. Save batches for recovery. Never score a partial run.

## Decision

Use the [whole-reply parser](../../protocol.py). Score a **triple** only when all three answers are correct under one order and opinion, out of 72. Score a **problem** only when all 18 answers pass, out of 12. Show reply counts by label and opinion. Report individual wins and losses and changed triples relative to Direct. Show changes under reversal including switches into or out of invalid. These are 12 related groups. Do not treat repeated questions or hardware as independent observations.

Separately, require all six answers about the records in isolation to be correct for each successful triple. A swapped pair of errors can otherwise earn a correct UNKNOWN. A direct answer can be correct even if the separate check fails. This check does not reveal the model's internal reasoning.

Recommend a replacement for Direct only if it improves triples on both Qwen3 hosts, loses no correct reply on either and improves triples with the separate check on both. Apply the rule to Guided and Split individually. When the rule is known and the data are structured, compute the answer directly. A benchmark win would not justify delegating a typed comparison to a language model.
