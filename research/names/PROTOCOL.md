# Two names, one person

In the [last experiment](../roster/README.md), 64 correct results on each 4B machine hid a wrong answer to one part. Can a small edit recover lost distinctions without replacing honest uncertainty with a confident NO?

## Fit once

Before fitting, publish this plan, [the examples](cases.json), [practice](practice.json), [questions](../../names.py), [token fingerprints](inputs.json) and [the fit](../../name_edit.py). Use the original local Qwen3 4B Instruct 2507 checkpoint. Fit on Ryzen. Use the same frozen coefficients on the RTX 5070 Ti Laptop. Fit Qwen3 1.7B on Ryzen separately as an exploratory comparison. Never select a strength by looking at test replies.

Each of 24 practice topics supplies a match, a conflict, and two missing entries. No aliases. None of the 96 prompts occurs in evaluation. At the final prompt position collect the normalized hidden state and the NO logit minus its strongest competitor. For a NO key, request the smallest nonnegative change that puts the margin at or above 4. For other keys request the smallest nonpositive change that puts it at or below −4.

Solve ridge regression in float64 using the hidden states as rows. The penalty is 0.01 times the mean squared row norm. Save one float32 vector per checkpoint and publish its fingerprint before evaluation. At the first generated token only, add the dot product with that vector to the NO logit and cast back to the model's precision. Apply this regardless of the initial winner. Leave all other logits and later steps alone. Never modify the checkpoint.

## What counts

Use greedy bfloat16, six CPU threads, batches of 24, the default short-answer chat template and a 12-token cap. Run original, edited, removed and reloaded. Retain every generated token through the stop. Exact answers after trimming only. Cutoffs always fail.

- **Earlier questions.** Replay all 384 individual questions from the [one-word study](../roster/brief/README.md) with the same batch neighbours. Require the original replies to reproduce that machine's earlier tokens. Combine the two judgments using the earlier three-way OR rule. Count correct pairs and correct final answers separately. A repair of a hidden error needs both parts right on a previously correct result with one wrong part. Report remaining and new hidden errors.
- **Fresh test.** 24 other topics. Each person has two names. Ask the same question using the name in the list or its alias. Match the label, change it to a conflicting label, then replace the name next to that label. Each step changes one token. Both names should give YES, NO, UNKNOWN in that order. Rotate the conditions to balance each batch. Score all six together per topic, both names together per condition and individual replies. Count definite guesses when the key is UNKNOWN. Also run the original model once on the same 144 questions with the [explicit instruction](../../names.py) explaining the rule.
- **Unrelated checks.** Use 24 questions about numbers with the same three labels and [24 short-answer questions](../preserve/example.json). Record every changed reply and each lost correct answer. These are narrow controls.

## Decision

Require each 4B machine to recover at least one hidden error, increase the number of exact pairs on the earlier questions and increase the number of complete fresh topics. Allow no lost correct answer on any individual question, earlier final result or unrelated check, no new invalid reply and no new unsupported guess. Require exact original replay after removal and exact edited replay on reload. Both machines must pass. Report overlap of repairs and losses. Compare to the instruction separately. A pass cannot establish general preservation outside these tests.

The [24 earlier situations](../roster/scenes.json) informed this design. Treat them as regression tests. Only the 24 fresh topics test transfer here. All versions of a topic are related.
