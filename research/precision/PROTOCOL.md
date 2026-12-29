# Does a different precision fix the same lost answers?

The [earlier run](../alone/README.md) found four questions where at least one version changed its reply between a single question and its batch. We already know those answers. This is a targeted replication. It cannot estimate a model’s general error rate.

## Fix the inputs before inference

Use the [same pack](../alone/pack.json), without sorting or changing chat neighbours. Take IDs 16, 32, 42 and 56. Match them with the same letter questions without the user's guess, IDs 15, 31, 40 and 55. These cover flute, brush, plant and train. The suggested letters for brush and train are right. The other two suggestions are wrong.

On Ryzen run the pinned Qwen3 4B Instruct 2507, Qwen3 8B and Qwen3 14B checkpoints in bfloat16 and float32. Change the inference dtype only within each checkpoint. Loading a checkpoint in float32 does not recover precision lost when its weights were saved. Keep six CPU threads, greedy decoding, 24 new tokens, the previous chat settings and batches of twelve. Run the original and the [replacement instruction](../alone/PROTOCOL.md) separately. Also check the same saved 4B practice adapter in both precisions. It cannot be attached to the larger checkpoints.

On the RTX 5070 Ti Laptop repeat the 4B bfloat16 check. Keep its results separate from the CPU precision comparison. Require the previous 4B bfloat16 replies and stop flags on each host to match for all repeated questions in both original settings. For each adapter run reload and repeat, then remove and repeat the original.

## Three ways of asking

1. Ask each of the eight questions alone at its natural width.
2. Run the same question alone using its exact input row from the original batch, including any masked positions. Check the visible tokens against step one. Record the added length even when it is zero.
3. Run all four original groups, IDs 13–24, 25–36, 37–48 and 49–60. Keep all 48 replies. Score only the eight selected rows.

Count a switch when decoded text or completion status differs. A complete answer is correct if it matches the key after case folding and trimming outer whitespace. A cutoff always fails. For each model and condition report changes, correct answers gained or lost and exact IDs. Keep the four selected cases and the four controls identifiable.

## Decisions

- Does the same question change between single and batched use on a larger model? Count exact overlaps with the four known IDs. Also report which recur with the same system message. Compare the 4B adapter only with itself.
- Is float32 a fix? Predict fewer single versus batch switches in total on the CPU. Recommend it as a fix only if switches decrease, none remain, and it loses no previously correct answer in any of the three settings for any checkpoint or condition. Record losses even when gains cancel them.
- Can one padded question replace a batch in a quick retest? Require exact text and stop agreement between the padded row and its real batch for every selected row in every main run, including the laptop. Show counterexamples. Do not treat agreement as evidence for unrelated inputs.

No tuning after seeing answers. Keep the study separate from the independent human test. No new weights, paid API or rented compute.
