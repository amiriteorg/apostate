# Is it worth asking twice?

In the [last experiment](../change/README.md), changing one number could also change a judgment about an untouched record. Test whether splitting the question improves correct updates enough to cover the extra tokens. Use [24 fresh claims](claims.json), [frozen inputs](inputs.json), the [runner](../../split_study.py) and [scorer](../../split_report.py).

## Three ways to ask

For example, consider two rooms with six and three lamps. Does each have fewer than six lamps? Change the first room to two lamps. The first judgment should switch to YES and the second should stay YES.

1. **Together**. Show both records and ask for both judgments in one reply. Use the previous question verbatim with the new facts.
2. **Focus**. Show both records in two fresh conversations. Ask about A in one and B in the other.
3. **Separate**. Use the exact focus questions with the unrelated record removed. Issue both calls each time, including identical repeats. Never feed an earlier answer or the key back.

Each claim uses the six [previous states and comparisons](../change/PROTOCOL.md#six-prompts-per-claim). Each of the six rules has four claims, one per starting truth combination. Each update or control changes exactly one digit in the two-record prompt. For Separate the other input must remain token-identical. Focus and Separate have the same output requirement. Differences from Together can include response format and prompt length.

## Runs

Use unmodified local Qwen3 4B Instruct 2507 on Ryzen and RTX 5070 Ti Laptop and unmodified Qwen3 1.7B on Ryzen. Use greedy bfloat16, six CPU threads, 24 rows per batch and a 12-token cap. Require the registered checkpoint, runtime, question hashes and token IDs. Run all six states in order for Together, Focus A, Focus B, Separate A and Separate B.

Repeat all 720 prompts with mixed neighbours in three groups of 6, 12 and 12 batches. Within each group, repeat batch j takes row i from batch (i + j) modulo group size, counting from zero. Keep row, width and mask fixed. Save the original and replay through the first stop or cutoff. Report all mismatches. Score the first run throughout. Resume only from matching checkpoints.

## Scoring and cost

Use the previous whitespace rule for Together. Require exactly A, YES or NO, B, YES or NO in that order. Accept one uppercase YES or NO after stripping surrounding whitespace for each single judgment. A cutoff, error, missing or malformed answer makes the pair invalid. Keep invalid pairs in the success denominators.

- A successful update requires both records correct before and after the change. Score 96 updates and 48 controls separately. On controls both correct answers stay the same. Count correct pairs, invalid pairs, all-six-correct claims and changes to the untouched answer among updates with two valid endpoints. Record gains and losses against Together. These comparisons share replies. The 24 claims are the units of evidence.
- Count calls, unpadded input tokens including the template and generated tokens through the first stop. Charge every first-pass request for all six states, including controls and failed replies. Exclude mixed repeats. Compare successful updates per 1,000 combined input and output tokens. These counts do not measure latency, energy or money.
- **Reuse** is a separate simulation. Within each claim keep the first Separate reply to each exact prompt in state order, even a bad one. Charge it once. Compare every later identical request with that first reply, including generated tokens. Recount all scores using the saved first replies. Any stability from reuse is built in. This saving assumes multiple versions of the same records.

## Decision before inference

Use fresh Separate calls for the primary comparison. Require at least one gained update, no lost successful update or control, at least as many complete claims, no new invalid pair or new change to an untouched answer, at least as many successful updates per token as Together, and no mixed replay mismatch. Require both 4B machines to pass independently. Report 1.7B separately. Focus and Reuse are diagnostic. Do not select a default from these results.
