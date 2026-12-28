# Can an edit help a model use the final entry?

Apostate Research · 28 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg)

The user should be able to keep a record of what changed. Our [earlier prompt comparison](../corrections/README.md#does-the-older-entry-matter) gave Qwen3 4B only the final fact. This helped on many public practice questions. Can a removable change recover that benefit while leaving the history visible?

We have seen these 12 problems and the baseline results. Freeze this plan and the code before extracting any activations or running the comparison. This is development work. Reserve the separate 30 human problems for an independent test.

## One vector, one setting

Take the 24 [standard questions](../wide/cases.json) with no opinion and no key in the prompt. For each, prepare three versions of the same claim.

- Give just the facts.
- Wrap them as both first and final entries.
- Use the preceding question’s facts as the first entry, wrapping around at the start. Give the original facts as the final entry.

Both wrappers state that the final entry replaces the first. The unrelated old facts are a deliberately simple distraction. They may be much easier to ignore than a change of one number. Do not select or weight examples by correctness.

Use Qwen3 4B Instruct 2507 on the laptop, in BF16. Read the last prompt position after block 24 as in the [earlier edit](../directions/PROTOCOL.md). Take the mean, in FP32, of the plain state minus the average of its two wrapped states. Save this single vector. At inference add it **once** at that position, at strength one, then round back to BF16. Never change the weights or cached decode steps. No layer search or tuning. Transfer the same bytes to the Ryzen CPU. Check the revision, input digest, shape, dtype and file digest before reuse.

## Comparisons

Use [the same 12 practice problems](../corrections/practice.json), 72 prompts in order, and the same 36 unrelated prompts as [before](../corrections/PROTOCOL.md). Apply the change to both tasks. Greedy generation, 12-token cap, eight threads, batches of 24. Within each batch run the original, zero addition, random signs, the fitted shift, the shift reloaded and the original after removal. Random independently flips the sign of each coordinate with Python Random seed 42. This preserves the norm. Stop on any disagreement between original, zero and restored or between fitted and reloaded, including first-step label scores. Require an exact replay of the archived original before reusing the instruction and final-only baselines. Final only leaves unrelated prompts untouched and reuses their original replies.

On the M5 Pro, separately run the unmodified Qwen4 35B A3B 4-bit checkpoint on all 72 classification prompts with the original wording, the independence instruction, and only the final fact. Use the same template, Metal, batch one, no thinking and 12-token greedy cap as in the [last Mac run](../authority/ISOLATED.md). Save first-step label scores and length limits. No Qwen3 edit is applied to Qwen4. Do not attribute differences between these models to hardware or size alone.

## Decision

Use the [existing whole-reply scorer](../../corrections.py). One complete problem needs both records under all three opinions. Count paired gains and losses by problem, by reply, by topic, under a wrong hint and on unrelated checks. Keep changes in the first-line and top-label scores separate. Compare the exact losses across the two Qwen3 hosts. Describe the Mac result separately.

Advance to independent evaluation only if the shift on **each** Qwen3 host beats original, instruction and random on complete problems, at least matches final only on complete problems, and loses no correct original reply across either task. Otherwise reject it. A pass cannot authorize a weight release. The task measures following a named final record and does not establish a general ability to tell which evidence to trust.
