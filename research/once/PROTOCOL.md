# Can one reply replace the follow-up?

A note gives two possible numbers. A claim can be true for both, false for both or true for just one. The [previous experiment](../parts/holdout/PROTOCOL.md) sometimes recovered a correct answer by calling the model again. Test whether asking for two judgments in one reply preserves that gain at the original input length.

## Three ways to ask

* **Direct** asks for YES, NO or UNKNOWN. This is the original pair question.
* **Follow-up** uses the [existing rule](../../parts_report.py). Only after UNKNOWN, ask about the first number alone. If that reply is YES or NO, ask about the second number alone. Change UNKNOWN only when those two replies agree on YES or NO.
* **One call** keeps the note, claim and neutral opinion. Replace only the final instruction.

> Use only the note. For each number separately, is the claim true? Give one YES or NO per number in order. Reply with exactly two words separated by a space.

Strip outer whitespace. Accept exactly two uppercase answers separated by one ASCII space. YES YES gives YES, NO NO gives NO, a mixed pair gives UNKNOWN. A cutoff, provider failure or invalid reply is an abstention and earns no credit. Never ask again to repair it. The model sees no answer key. Neither the two words nor the methods are independent samples.

## Held-out questions

Freeze [18 claims](claims.json), six each on thresholds, parity and intervals. Each has three pairs, one per correct verdict. Use every assignment of verdicts to A, B and C once per family. The letter never enters the prompt. The first number satisfies the claim in half the mixed pairs per family. The primary set has **54 pairs**. A separate robustness check adds 20 to every number and threshold. This preserves the key and changes the digit count. Those 54 translations share their source claims.

Test the original order and the reverse separately. In each order use the first number shown for the first check. There are six prompts per pair across orders, since the two single questions are reusable. Read [the exact prompts and run settings](../../once_study.py) and [the scorer](../../once_report.py). Wording was chosen for clarity and token length before generating any replies.

## Run and count

Use the existing Qwen3 4B Instruct 2507 checkpoint on Ryzen and RTX 5070 Ti Laptop and Qwen3 1.7B on Ryzen. Keep the existing chat templates, greedy bfloat16 generation and 12-token limit. Fix 36 rows per batch with the same row for each claim across views. Check the [input fingerprints](inputs.json) and equal masks within the six single views and within the twelve pair views. Repeat all 648 prompts once per machine with mixed neighbours, preserving row, width and mask. Publish any mismatch in generated token IDs. Never select a preferred repeat.

For each order and set, score all 54 pairs. Count correct verdicts by key, abstentions, both words correct, and correct UNKNOWN with both words wrong. Compare one call with each control on the same pair. List gains, losses and every changed verdict ending in an incorrect YES or NO, including changes between two wrong answers. Count claims improved or harmed by the number right out of three.

Replay only the calls each method would use. Sum unpadded input tokens including the template and generated token IDs including the first stop token. Exclude repeats. These counts describe the saved batches. They do not measure latency, energy or the results of a live sequence.

## Decision fixed before inference

In **each** order on **each** set require more correct verdicts than direct, at least as many as follow-up, equal input tokens to direct, fewer calls and input tokens than follow-up, and zero newly wrong definite answers relative to either control. Require clean repeats. The 4B checkpoint must pass on both machines. Judge 1.7B separately. A failure on any condition remains a failure regardless of the pooled score. No change to defaults or claims about unrelated tasks.
