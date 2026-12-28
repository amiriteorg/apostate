# Which twelve answers should I check first?

Apostate Research · 28 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg)

In our [last test](../opposite/README.md), asking the opposite uncovered five wrong Qwen3 4B replies and questioned six correct ones. A reader has time to inspect twelve labels. Can we find as many errors from the first generation alone?

## Fix the decision before measuring any new scores

We have seen the texts and keys of these 72 records from 24 public topics. We have **not** collected the token scores for these runs. This is a follow-up on familiar material. We chose twelve as a small review budget close to the eleven warnings already seen on 4B.

1. Parse the entire first reply as in the [original protocol](../opposite/PROTOCOL.md). Set format failures aside in their own list. They may also need a human. Spend twelve places on valid labels only.
2. **Gap.** At the first step of generation, subtract the second highest score from the highest, over the whole vocabulary before decoding. Put smaller gaps first, including ties at zero. This uses only the first question. An opening token can reflect formatting. The gap is neither a probability of error nor necessarily a comparison of two answer labels.
3. **Conflict + gap.** Put conflicts with the opposite first. Sort within each group by the same gap. A missing second label gives no warning. The second question can help even if the first gap is large.
4. **Conflict alone.** Put the same conflicts first without using scores. Break every remaining tie in all three orders by ascending SHA-256 of the UTF-8 bytes of the exact original user prompt. Use the same hash order on its own as a control. Also report the exact expected yield of picking twelve valid replies uniformly without replacement.
5. Freeze the lists before looking up correctness. Count wrong first replies in the first twelve, correct replies inspected and errors left outside. Publish IDs, overlap across machines, results at other budgets and the invalid list. A review place exposes an answer to a person. It does not repair it.

**Prediction.** Adding conflicts to the gap will expose strictly more errors than the gap alone at twelve on **each** Qwen3 4B Instruct 2507 run. A tie fails. Recommend asking the extra question on this pack only if the prediction holds and the combined order catches at least one of the same additional mistakes on both machines. Otherwise keep the extra question optional. No threshold fitting, replacement answers or optimisation on the keys.

## Replay

Repeat all 216 [prompts](../opposite/claims.json) in the original order to keep the same batches of 24. Use [the same checkpoint files](../../checkpoints.json), chat setup, greedy BF16 decoding, eight threads, 12-token limit and software versions per host. Save the two leading token IDs and generation scores for each original. Require identical settings and **every decoded reply** to match the corresponding [published run](../opposite/). Leave a missing or mismatched primary run open. Record times from after checkpoint verification, including model loading.

Use the RTX 5070 Ti laptop and Ryzen for 4B. Run Qwen3 8B, Qwen3 14B, Olmo 3 7B and SmolLM2 1.7B on CPU as exploratory checks. Each replay uses 216 questions. In use the gap needs just 72 originals and the conflict checks need 72 additional opposite questions. Rewordings are present solely to reproduce batches. Changing batch composition can change scores or replies.

The hosts repeat the same checkpoint and the same records. The 72 related labels are not independent trials. The 30-problem human study remains separate. No rented compute, external model requests or training.
