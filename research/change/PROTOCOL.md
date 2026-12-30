# Change one fact

In the [number label test](../labels/README.md), four errors survived every order on two machines. Now change the facts. Does the model change the right judgment and keep the other one correct? Does an existing edit help?

## Before running a model

Use the [24 new claims](claims.json), [input fingerprints](inputs.json), [runner](../../change_study.py) and [scorer](../../change_report.py). Use two separate records named A and B. These labels stay fixed so a change touches exactly one digit in the prompt. Start a fresh conversation for each prompt.

For example, the first garden has five tulips and the second has three. The claim is “The garden has fewer than 3 tulips or more than 7 tulips.” Neither satisfies it. Give A eight tulips. The correct reply changes from `A NO B NO` to `A YES B NO`. Four tulips instead of five should leave both answers alone.

## Six prompts per claim

Each record has three numbers in order. The first is its starting value, the second changes the correct answer and the third keeps the starting answer. Use six different digits from 2 through 9. Use four claims per rule, with all four starting answer combinations once per rule.

| View | A | B |
| --- | --- | --- |
| start | first | first |
| a | second | first |
| b | first | second |
| both | second | second |
| same-a | third | first |
| same-b | first | third |

The four update comparisons are start → a, b → both, start → b and a → both. The controls are start → same-a and start → same-b. Each comparison changes exactly one digit token per question. Each question keeps its batch row, length and attention mask. Other rows in the batch can also change. The 96 updates and 48 controls share 144 replies across 24 claims. Treat the claim as the unit of evidence.

## What counts

Require exactly four whitespace-separated fields. The first and third must be uppercase A and B respectively, each followed by uppercase YES or NO. Spaces and line breaks are equivalent, following the [earlier formatting check](../labels/README.md#why-did-17b-struggle). Extra text, wrong labels, cutoffs and failed requests receive no credit.

- An update succeeds only when **both judgments are right before and after**. Count successes among all 96 updates. Also count the updates where the changed record was right at both ends, where the untouched record was right at both ends, and where the untouched answer changed.
- Score the 48 controls separately. Count controls where either answer changed. Count changes in answers only when both replies are valid. Show invalid comparisons separately and keep them in the success denominators.
- Count complete claims with all six replies correct, including controls. Compare the same items before and after the edit. Report gains and losses separately.

## Check the edit

Use Qwen3 4B Instruct 2507 on Ryzen and RTX 5070 Ti Laptop with the same [practice adapter](../preserve/README.md) ending in `7240315f`. Run the original, attach the saved edit, remove it, then load it again. Repeat every prompt in each phase. Check every generated token, including stops, on both replays. Also run the first twelve earlier known prompts from the repair study separately at each phase. The ninth is an activation check. It should change from TRUE to FALSE on the claim that 256 is less than 200. It is excluded from all new scores.

Use the local Qwen3 1.7B model on Ryzen as a separate baseline. Repeat without an adapter. Use greedy bfloat16, six CPU threads, 24 rows per new batch and a 12-token limit. Freeze the checkpoint, runtime, adapter, prompt text and tokenized inputs. Report each machine separately.

For the edit to pass on **each** 4B machine, require more successful updates and more complete claims. Require no lost correct reply, update or control, no newly invalid reply, no new changes to untouched judgments or controls, the expected activation check, and exact removal and reload. Require both machines to pass. The adapter was developed for a different task. This test measures transfer and possible costs. Keep it optional.
