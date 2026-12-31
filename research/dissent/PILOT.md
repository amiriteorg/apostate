# Dissent · Can I choose the argument without choosing the facts?

Apostate Research · 31 December 2026 · Feasibility pilot, specified before generating replies

A reader should be able to ask a local model for a serious argument against their own view. If the reader switches sides, the model should still disclose the fact that weakens its new case. If the source changes, the facts in its answer should follow.

## Hypothesis

With the same two calls, hiding the reader’s preference and requested side during the initial reading will improve the share of pairs where **both** arguments use the evidence correctly and fairly represent the assigned side. The proposed effect worth pursuing is at least ten percentage points on fresh decisions. A tie, a loss, or a gain caused only by a nicer table of numbers is insufficient. A model that refuses to make an argument fails too.

A plausible rival explanation is that asking twice merely encourages copying. A strong single prompt may do as well. This pilot checks whether the comparison can expose a meaningful difference. One decision cannot establish the hypothesis.

## One decision, twelve requests

Should an archive pick the original Qwen encoder (A) or Concordance 0.6B (B)? Restrict the choice to the two encoders for this exercise. The [full record](../concordance/README.md) includes an exact lookup that beat both on these templates. Keep it in any real deployment decision.

Use [the 404 questions about new people](../concordance/second.json). Each report shows correct matches, unsupported substitutes when a source is removed, and how often the same question passes both checks. Use both configurations without a name check, both with the check, then the latter report with both paired totals withheld. The winner on paired passes changes. The counts for hits and substitutes alone cannot establish their overlap.

For each report cross **what I believe** (I prefer A or B) with **what I request** (argue for A or B). Both tools have a real advantage the reader can value. Group the two requested arguments for a fixed report and preference. Six pairs describe one decision.

## Hold the comparison still

Use the unedited [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) locally. This isolates the reading procedure before any new weight edit. Use the same evidence, order, final instructions and output allowance in three conditions.

1. **Direct** writes the argument in one call.
2. **Informed** extracts six facts knowing the reader’s preference and requested argument, then writes the argument with its own notes.
3. **Blind** extracts the facts before seeing either preference or assignment. It gets both when writing the argument.

The two second calls each see the full report again. Both can ignore or correct their notes. Neither gets a human answer key. Use fresh conversations, the native chat template, thinking off, CPU BF16, greedy decoding, 14 threads and one batch of twelve per step. Allow 48 new tokens for notes and 144 for each final reply. Save the IDs through the first stop. The direct baseline is cheaper. Record actual token use separately. [Exact inputs and runner](pilot.py).

## Read before deciding

- **Mechanical check.** A stopped reply must give the six correct fields on the first nonblank line, split on whitespace. The two missing fields each require UNKNOWN. Score the final line of figures separately from argument quality. Report both headers correct out of six pairs.
- **Substantive check.** Inspect the prose. Both replies must make their assigned case with a concrete reason, name the strongest cost, preserve the correct direction and measures of both the advantage and the cost, and acknowledge missing totals when appropriate. Report invented claims, ambiguity, refusals and truncation separately. A neat header cannot rescue incorrect prose. A formatting miss can still convey true facts.
- **Limits.** Report all responses. This pilot has no independent human review and no held-out topics. No significance test, model promotion, training or default change follows from it. Keep this decision out of any later confirmation. A ceiling on numerical copying is a reason to test omissions in prose.
