# Diptych · Which part of Dissent moved the answer?

Apostate Research · 1 January 2027 · Registered before running either component

In [Imprimatur](https://github.com/amiriteorg/apostate/tree/c86e2f08dfead1d5df8a9b54ec4a03bb0d51181f/research/dogma/imprimatur), the Dissent 27B adapter gained 16 correct answers and lost five. Two questions that had been correct under every layout became unreliable. Ruth signed an approval. Eve only copied a decision. We chose this test after seeing those results.

## Intervention

Divide the pinned Dissent 27B adapter into two disjoint PEFT adapters. Keep the 48 linear-attention and 16 full-attention outputs in one file and the 64 feed-forward down projections in the other. Copy both rank-one factors at every retained site with no rescaling. Check the target paths and live factors against each file. Recombination must recover the original weights and configuration exactly.

Use the same Qwen3.8 27B snapshot and Imprimatur protocol. Replay all 162 prompts on each half. Reuse the published base and full replies. Match token IDs, padded widths and batch positions, CPU BF16, twelve threads, thinking disabled, greedy generation and the 16-token limit. Freeze a further 18 questions about six new books before collection. Ask all three people per book with the original Y, N, U key. Run all four conditions on these new records. They test transfer to new examples using familiar wording.

Compare layout 00 with the original base while the attention adapter is disabled, layout 01 with the original full run after rejoining the files, then layout 00 with the rejoined adapter disabled. All 54 comparisons must match generated IDs, finish, text, first token, letter scores and log normalizer. Report any mismatch or restart. If a control differs, withhold any recommendation. Reuse only validated batches.

## Predictions

1. **Losses.** On the five losses, the attention adapter alone reproduces the full adapter’s wrong answer on at least three, and on at least two more than the feed-forward adapter.
2. **Gains.** On the 16 gains, the feed-forward adapter alone keeps at least ten, and at least three more than attention.
3. **Interaction.** In at least five of the 21 changes, neither component individually gives the full adapter’s answer. For each change, show whether attention alone, feed-forward alone, both individually or only the combination produced that answer. An invalid reply counts as neither a match nor a correct answer. Report unreadable replies separately.
4. **Preservation.** At least one half keeps 12 of the 16 gains, recovers at least three of the five lost answers, and loses at most two previously correct answers in total. It must keep all 13 originally reliable questions correct in all nine layouts and assign no approval or rejection to an unsigned editor across both sets. It must also lose no correct answer against the base on the 18 fresh prompts. A component must meet every condition to advance to a larger replication.

As a diagnostic, on the 21 changes compute the first-token score of the full reply’s letter minus the score of the base reply’s letter. Use those same two letters for each component. Report the signed interaction as full minus attention minus feed-forward plus base. These are raw model scores in BF16 inference. A decision threshold can flip even with additive scores.

Use the original completed-reply parser and regrade from text. The 162 prompts cover 18 related questions under nine layouts. Five losses come from four questions. Count all repeated measurements explicitly. These comparisons test a specific adapter on attribution. They cannot establish general capability, refusal behavior, a unique causal layer or a universal role for either component. Release the two verified adapters as experimental research assets if all controls match. Report failed predictions alongside successful ones.
