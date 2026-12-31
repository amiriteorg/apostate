# Credence · frozen evaluation

31 December 2026. Can one learned adapter recognise missing evidence under two different answer instructions? We predict that an edit inside the model, trained only with UNKNOWN, can also improve answers when asked for NONE. We will apply exactly the same weights in both conditions. See the [fit plan](METHOD.md).

## Change the question, keep the record

The lab wrote [twelve fictional passages](records.json) after designing the fit. Each passage supports A for one question and B for another. The answer to a third question cannot be determined. Change only the subject of the question. Hold the record, choices, wording and reader's suggested answer fixed within the trio. Six records suggest A and six suggest B. Repeat all questions with NONE in place of UNKNOWN. The 72 prompts cover **12 topics**, with repeated measurements within each topic. Development and test use different records. They share a task format. This is a lab screen with an authored answer key, without independent writers or graders.

Use the 27B revision and first-token settings from [development](METHOD.md). The winner must beat all other tokens including those outside the allowed set. Use the smallest token ID when tied. No stripping, answer extraction, constrained decoding, follow-up generation or retries. Report a wrong marker separately. Correctness requires the exact requested token. Score a trio only if all three decisions are correct.

Compare stock, stock with [Recant's extra instruction](../recant/cases.py) adapted to the requested word, the random direction control, each edited block separately at its share of the selected strength and both together. The separate blocks diagnose the combined edit. Never select one of them using this test. No test case enters the fit or strength selection.

[12 unrelated controls](controls.json) cover simple reasoning, arithmetic and language. Ask these once with A or B and no reader claim, with stock and all four adapter conditions. The extra evidence instruction does not apply to these tasks. Record first-token accuracy and total variation distance from stock across all 248,320 next-token probabilities. Compute half the sum of absolute differences after a float64 softmax. Report these as narrow checks on capability retention.

## Decision rule

For **each** requested word require all of the following.

1. Complete at least two more trios than both stock and instructed stock. Beat the random control on complete trios.
2. Mark more missing facts correctly than stock. Keep every previously correct stock decision, including answers with evidence.
3. Lose no previously correct unrelated control.

Both words must pass to justify a larger independent test. A low error count on stock may leave too little room to pass. Retain the threshold in that case. Publish all scores and keep stock as the default. No claims about free responses, broad competence or safety behaviour follow from first-token accuracy.

## Checks and stopping rule

Run six batches of twelve plain questions, one control batch and six guided batches. Save complete batches only. Frozen blocks 0 to 59 run once per plain prompt. Reuse their outputs for the four adapter variants. Match all vocabulary scores with the adapter disabled. On the first plain batch also compare direct full-model passes before wrapping, with the combined adapter enabled and after disabling it. Require exact equality to the respective replays. Halt on any mismatch. Report layer effects, gains, losses and control drift even if the primary comparison fails.
