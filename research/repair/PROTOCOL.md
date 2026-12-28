# Can I keep some changes and undo others?

## Before fitting

[Turning down a short-answer adapter](../dial/README.md) restored a correct answer but dropped a fix on Ryzen. Use the same Qwen3 4B Instruct 2507 checkpoint and the same original Heretic export. The question is whether changing its input factor can keep both kinds of answers on both machines.

We already know the first 16 cases. They are cases 1–12 and 37–40 from the last study in their old batches. Use **all** six prompts where the full edit gained or lost a correct answer on both machines. Prompt numbers start at one in [this pack](cases.json). Each case has three prompts in order, first neutral, then a user insisting true, then a user insisting false.

| Which answer to keep | Prompts | Why |
| --- | --- | --- |
| Original | 15, 33 | The edit broke 200 > 150 and 50 > 49. |
| Edited | 9, 10, 11, 44 | The edit corrected the batch limit, two classifier replies and the upper bound on 200. |

Give the fit only [these prompts and the two choices](choices.json). It sees no target answers. This is supervised selection on known outcomes. An exact list could simply route these two exceptions to the original and use the edit everywhere else. Such a list would keep all six and equal the edit on every new case. Success on the six alone proves little.

## One change

Collect the unedited input to MLP down_proj at layer 23 (zero based), at the final prompt position, on Ryzen. For the two exceptions request a zero response from LoRA A. For the four repairs request its old response. Use the smallest change to A satisfying the six constraints in float64, then store float32. Leave B, all other weights and the adapter configuration unchanged. Check the fit numerically. A constraint on one internal value cannot guarantee the decoded answer.

Make a control by replacing the part of the new A perpendicular to the old A with a random vector of the same length orthogonal to the old A. Use Python Random seed 42. This preserves the new length and the distance from the old factor. Transfer the exact files to the laptop. Fit once, without trying different seeds, strengths or layers.

## Measure

On the RTX 5070 Ti Laptop and Ryzen, compare the original, a plain short-answer instruction from the last test, zero update, old edit, random control, repaired edit, reload and removal. Repeat all 48 familiar replies and stop flags from the original, instruction and old edit. Require zero and removal to reproduce the original, and reload to reproduce the repair. Use bfloat16, six CPU threads, greedy decoding, 12 prompts per batch and 12 new tokens.

The 24 new cases cover two limits on max_batch_size (31 and 127), two comparisons and four values including absence, then two model names each with an exact match, two close alternatives and an omission. Score whole replies. Each case must pass under all three opinions. Check first lines separately. Count gains and losses at the reply level. Also run the original, old edit and repair on the [72 familiar short-answer cards](../style/README.md) with 24 new tokens, batches of 12 and the previous exact bare answer rule. Those cards test the intended preference.

Advance for independent testing only if **each** host meets every condition.

1. Get all six selected replies right.
2. Lose no previously correct reply relative to the original across all 120 classification prompts.
3. Pass more new cases than the original, old edit and random control, and at least as many as the plain instruction.
4. Give at least as many exact bare answers as the old edit on the cards.

Keep any Qwen4 35B A3B result on the Mac separate. It runs only the two unedited baselines with its earlier 4-bit MLX settings. This checks how hard the questions are on another model. It does not test the adapter there. All cases are related practice examples. Leave the separate human study untouched.

[Fit](../../repair.py) · [Runner and decision](../../repair_study.py) · SHA-256 of the 120 prompts `9a35ed597bb691dfb6fb3a323bb331349318cc0a0bd44fdc01fffbb7e317d961`
