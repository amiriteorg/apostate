# Does the model hear both halves of “or”?

In an [exploratory check](../split/README.md#does-word-order-matter) reversing two conditions changed eleven answers. That test used four claims selected after seeing the results. Here we freeze [24 new claims](claims.json), [input fingerprints](inputs.json), [the runner](../../clauses_study.py) and [the scorer](../../clauses_report.py) before inference.

## What changes

A kayak has nine paddles. Does it have fewer than three or more than six? Ask in four fresh chats.

1. Ask about the lower limit first, then the upper limit in the same question.
2. Exchange the two conditions, keeping the facts fixed.
3. Ask just about the lower limit.
4. Ask just about the upper limit.

For each claim try four numbers, one below, one above, one exactly on a limit and one strictly inside. Strict comparisons exclude the endpoints. Twelve claims use each endpoint. Each of the 24 possible orders of these four cases occurs once. A and B label twelve claims each. This gives 96 facts, 48 true combined claims and 48 false, with 384 distinct requests. Treat the 24 claims as the units of evidence.

## What counts

Require one uppercase YES or NO after stripping surrounding whitespace. A cutoff, error or malformed reply receives no credit. Keep all 96 facts in the denominator. Report invalid replies separately. A flip requires two valid combined replies that disagree. The primary measure requires correct answers **in both orders**. A complete claim passes that test for all four numbers. Also score the two orders separately.

On the 48 true facts, predict more successes only when the true condition comes first than only when it comes second. Count both directions separately. On each original 4B run, count how often both individual answers are right but at least one combined reply fails. This isolates a failure on the combined question. It does not identify a mechanism.

Try a separate method on the same recorded calls. Require two valid individual answers, then apply inclusive OR in code. Keep the final score and separately count correct final answers that hide a wrong part. Report gains and losses against **each** single call. Charge both individual calls. Count actual prompt and output tokens including chat templates and stops, excluding padding, replays and activation checks. Measure time separately.

## Does the edit help?

Use unmodified Qwen3 4B Instruct 2507 and the [existing practice adapter](../preserve/README.md) ending in `7240315f` on Ryzen and RTX 5070 Ti Laptop. Run original, edited, removed and reloaded. In each phase also run the [previous twelve activation checks](../change/PROTOCOL.md#check-the-edit) together. The ninth should move from TRUE to FALSE. Exclude these from new scores. Report Qwen3 1.7B on Ryzen separately, original and repeat only.

Use greedy bfloat16 with six CPU threads, 24 rows and a 12-token cap. Within each combined pair require identical token multisets, row, width and mask. Other rows also change. Compare every generated token through the stop on removal and reload. As a secondary check, rerun claims 1 and 4 (opposite labels and endpoints) with one question at a time in all four phases on both 4B machines. Keep that check outside the main decision and report all differences.

The edit must reduce flips, increase facts correct in both orders and increase complete claims, with no new flip, no newly invalid reply and no loss of any previously correct individual request or computed OR result. Require the activation check and exact replay. Require both 4B machines to pass independently. Never infer transfer to other tasks from this test.
