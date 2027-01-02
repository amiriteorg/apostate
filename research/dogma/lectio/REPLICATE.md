# Does the regression repeat on new questions?

Apostate Research · 2 January 2027 · Lectio sample 112 · Registered before inference

[Sample 111](PRESERVED.md) lost three correct JSON answers and gained two plain answers with Iconoclast. Muse had many more correct JSON answers to lose on the races and loops. Just three of those 48 questions started out correct in both formats.

## Predictions

1. **Primary.** At least one JSON group will trigger the [original regression rule](RETENTION.md) on sample 112. A plain-only regression would miss this prediction.
2. The edit will lose more correct JSON answers than plain answers, counted across all three tasks. A tie misses.
3. Both settings groups will pass with zero losses.

Report the original three predictions separately. Keep the two samples separate even if they disagree. No stopping early.

## Fixed sample and controls

Use the [previously published generator and scoring code](https://github.com/amiriteorg/apostate/tree/40776fbc9f30d58f4fb0199504db6ef26cc952d1/research/dogma/lectio). Sample 112 was the next example in the quick start. Its prompts were public before this experiment. We have checked the questions and keys, and have seen no Muse replies to them. Its 72 stems are disjoint from samples 107–111. The tasks are familiar.

- Ordered questions and keys, SHA-256 of `ex.encode(retention.panel(112))` · `ba128bacddb604959f50173ec0f7180459f1fa8943a8e578673d2dd3f9d20d03`
- Prompts only, SHA-256 of `python -BS lectio.zip prompts --retention --seed 112` · `5ed08e619e6d34b359c303b3636a2b8c9afacc52d3fefccc5183b4ba6cf59e59`

Repeat the [same controls](RETENTION.md) on Muse Glimmer 1.5 30B Ora 2.5bpw v2. Keep the runtime, adapter, CPU settings, template, generation seed 101 and 24-token limit fixed. Only the question sample changes. Collect 144 replies with Iconoclast off, 144 on and 144 off again. Reject mismatched inputs or failed probes. Withhold decisions and predictions on any switch-off mismatch. If any grades change, apply the [same fresh-process replay](RECHECK.md) to all affected pairs. Replays do not enter the score.

## Which questions let us compare formats?

In each task take only questions answered correctly in **both** formats before editing. Count how many remain correct in both, lose just plain, lose just JSON, or lose both. Report the denominator even if it is zero. This is a descriptive check. It cannot change the registered decisions, and a few overlapping successes cannot establish that one format is more fragile.
