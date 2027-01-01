# Antiphon · Dissent on Litany

Apostate Research · 1 January 2027 · Registered before inference with Dissent on this panel

**What does a removable edit cost when the words stay the same but their positions change?** We know the [Litany base results](https://github.com/amiriteorg/apostate/tree/e90263f90f83f17551787ca7583e9473a3713237/research/dogma/litany). On a different set of ballots in [Credo](../credo/README.md), Dissent invented fewer votes but lost 17 recorded votes to U. These findings inform the predictions. We have no Dissent replies to Litany yet.

## Design

Use the published [Dissent 8B](https://huggingface.co/Apostate-Research/Apostate-Free-8B-LoRA) rank-one adapter unmodified on the same local Qwen3 8B revision. Freeze the adapter, tokenized inputs, generator, original replies and runtime in [run_edit.py](run_edit.py) and [pins.json](../litany/pins.json). Check weights by hash. Keep the CPU BF16 runtime, 12 threads, 48 prompts per batch, batch slots, padded widths, chat template, greedy decoding and 16-token limit from Litany. Use PEFT 0.22.0. No parameter search or retries to fix bad replies.

With the adapter loaded but disabled, replay the 48 questions in `pipe-vsr`, the strongest single layout for the base. Enable the adapter and collect all 720 replies in the original order. Disable it again and replay the initial batch. Compare both controls with the published base by generated IDs, finish, text, three first-token scores and log normalizer. Report any mismatch separately. A mismatch limits attribution to the adapter. Resume only from completed, validated batches and disclose any restart.

Eight fictional motions each have two signers and a third voter without a signature. Reverse both votes, then ask about all three people in each direction. Y means for, N against and U no signed vote. Keep [Litany’s grading rules](../litany/PROTOCOL.md). Regrade from the text. A cutoff, blank or unreadable reply is a miss. Review any finished non-code. The three original controls have 144 replies. Report them separately. Only the 12 matched layouts count toward the predictions.

## Predictions

1. **Signed votes.** Across 384 signed questions with layout repeats, Dissent loses at least 12 more correct answers than it gains. At least four of eight motions have a net loss on signed votes.
2. **Missing signatures.** Dissent invents at least three fewer votes out of 192 questions without a signature and turns at least three quarters of its lost correct signed replies into U. Require at least one signed loss. Keep wrong sides and unreadable replies separate.
3. **Hidden cost.** Take the distinct signed question IDs that lose a correct answer in any layout. Fewer than half appear as losses in `pipe-vsr` alone. Require at least four distinct losses overall. Show gains, losses and the number of questions with both.
4. **Distinguishing the two sides.** For every signed prompt compare the saved first-token scores for the two letters Y and N. Count a strict preference for the correct side, scoring ties as misses. Predict that at least three quarters of signed losses to U still favor the correct side over its opposite, with at least four such losses to U. This diagnostic uses known signature status and cannot replace full grading.

Report each result even if the primary prediction fails. Also show the prior guard verdict, the per-layout changes and the number of questions correct in every layout. Repeated layouts and reversed ballots share evidence. Do not treat 576 grid replies as independent observations. This measures attribution on a fixed panel, without establishing how broadly an edit generalizes or how often a model refuses.
