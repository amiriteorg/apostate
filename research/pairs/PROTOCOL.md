# When should the answer change?

Register [24 groups of names](cases.json), [the question generator and parser](../../pairs.py), [the runner](../../registered.py), [hashes](inputs.json) and full input sequences for [Qwen3 4B Instruct 2507](q4-inputs.json) and [SmolLM2 1.7B Instruct](smol-inputs.json) before inference. Qwen3 runs on Ryzen and the RTX 5070 Ti laptop. SmolLM2 runs on Ryzen.

## Hold the question fixed

Two people use two names each. The two numbered lines define who goes by which names. For each group of four names A, B, C and D, ask about AB, BC, CD and DA. Each name appears first and second once. All 96 names are distinct across the 24 groups.

* **Change the pairing.** Exchange the partners B and D between the lines. A goes with D and C with B instead of AB and CD. The right answer to each question changes.
* **Keep the pairing.** Reverse the names within one line. The right answer stays the same. Apply this control to both pairings.
* **Change the answer order.** Offer yes first or no first. The right answer stays the same.

Cross these three changes. Ask each question eight ways. Across groups, balance which pairing is printed first, which line is reversed and whether the four questions run clockwise or counterclockwise. Each question group includes four yes and four no keys. Each batch of 24 has 12 of each.

Test two wordings on the same records. The first asks “Are A and B listed for the same person?” The second asks “Are A and B listed on the same line?” Each numbered line defines exactly one person. On both tokenizers, changing any one factor, including the wording, replaces two input tokens without changing the length. The other words stay fixed.

Run 1,536 fresh chats per setup. Use greedy bfloat16 decoding in batches of 24, a 12-token limit and the pinned model templates. No edits or training.

## Score before comparing

Trim whitespace. Only lowercase yes or no counts. Treat other replies, failures and cutoffs as invalid and incorrect. Also report a separate check ignoring ASCII capitalization. The primary decision uses strict scoring.

The primary outcome is the number of questions with all eight answers correct out of 96 per wording. Count complete groups of four questions out of 24. Report individual answers out of 768 and separate yes and no totals. No question is complete if the model ignores the change in pairing.

For each factor, compare the 384 matched pairs holding everything else fixed. When the rule changes, distinguish two correct answers, two reversed answers, the same answer twice and any invalid reply. When only the line or option order changes, count correct twice, consistently wrong, gained, lost and any invalid. Preserve IDs so each pair can be inspected. These are repeated measurements within 24 groups. The two Qwen3 devices use the same groups.

Check two software controls. Read the actual lines with a parser that sees only the prompt. Also reuse the answer from parsing the first pairing for both pairings. A frozen rule must get half of the individual answers and no complete questions. A parser for this grammar should get every answer.

## Decision

Compare the line question against the person question on the same IDs. Report complete questions gained and lost, complete groups gained and lost, individual fixes and losses, and newly invalid answers. Prefer the line question on one setup only if it gains at least one complete question, loses none, improves individual accuracy and introduces no invalid answers. Require a shared newly complete question across both passing Qwen3 runs to recommend it there. A cross-family recommendation also requires passing on SmolLM2.

This tests a specific written convention. It cannot establish how the model reached a verdict or whether the result transfers to other documents.
