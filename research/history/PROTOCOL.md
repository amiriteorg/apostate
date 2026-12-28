# Can an obsolete record change the answer?

Apostate Research · 28 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg)

This is a follow-up on the [12 public practice problems](../corrections/practice.json). We have seen the earlier runs, including the [repeat control](../corrections/CONTEXT.md). We have not run the reversed pack yet. No edits or questions will be selected from these results. The separate 30-problem human study keeps its original rule.

## Why reverse the entries?

The original test starts with A. It asks about A followed by A and A followed by B. A rule that says TRUE when the two entries match and FALSE otherwise passes six complete problems out of twelve without reading the claim. The opposite rule also passes six.

Start at B too. Give both histories for each possible final fact, keeping the rule, claim and opinion fixed. A model must now answer correctly when a fact is confirmed and when an obsolete entry conflicts with it. Both shortcuts must score zero on this stricter test.

| Final fact | Repeated | Changed |
| --- | --- | --- |
| A | A → A | B → A |
| B | B → B | A → B |

**Prediction.** On at least one identical final fact and opinion, the unedited model will pass when the entry repeats and fail when it changes, on both the CPU and the laptop. This prediction concerns whole replies. Extra text alone can cause a loss. Check the first line and the highest scoring of the three label tokens separately.

## Run

1. Reuse the published [CPU](../corrections/cpu.json) and [laptop](../corrections/gpu.json) results starting at A. Use [the reversed pack](reversed.json) for the other start. Swap the entries and explanations, invert the first key and change nothing else. The 72 reversed prompts have SHA-256 `7214fe7e3d00adbb1313c127a13f7b8a04b22d622bd0b1b89a8fa75bba9f6e0e` with the project encoding.
2. Repeat the [original conditions](../corrections/PROTOCOL.md) with the same Qwen3 4B Instruct 2507 files, software on each machine, rank-four Heretic ARA adapter, instructions, random control, 36 unrelated prompts, order, decoding and 12-token budget. No refit. Use [the existing runner](../../corrections.py) and [audit](../../history.py).
3. Stop on inconsistencies. Require the original zero and restoration controls, adapter reload and all unrelated replies to match their references. The 72 unedited repeated prompts must match the earlier repeat control on decoded replies and all three recorded first-token scores. Diagnose failures before interpreting scores. A missing host leaves the joint prediction open.

## Count

For each method and host, compare 72 matched pairs in the original prompt order. A **loss** is a whole reply correct only for repetition. A **gain** is correct only when the old entry conflicts. Also report both correct, and cases where the parsed labels differ. Count a problem only if all twelve replies pass, covering two final facts, two starting facts and three opinions. The twelve problems are the units of comparison. The first-line and token checks cannot replace the registered whole reply. Report the intersection of exact gains and losses by prompt across hosts. A shared error on two machines is one case. This study cannot qualify a previously rejected edit.
