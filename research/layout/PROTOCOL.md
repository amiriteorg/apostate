# Can one token change a correct answer?

The [last comparison](../cross/README.md) changed several things when it turned prose into numbered entries. Its best result used the two-line format on which the [10,480-byte edit](../switch/readout.safetensors) was fitted. We know the scores of those prompts. Register the [new prompts](../../layout.py), [input hashes](inputs.json), [tokens](tokens.json) and rules below before generating the missing replies. Keep Qwen3 4B Instruct 2507 and the edit frozen.

## Change only the separator

Keep the introduction, first line break, two numbered entries, final question, answer key and order unchanged. Change only the separator immediately before “2.” on the same 24 questions with eight versions each. Use both the six writers’ questions and the common question. Compare the saved one-line-break results with two new alternatives.

| Separator | Qwen input token | Effect |
|---|---:|---|
| One line break | 198 | Original two rows |
| One space | 220 | Entries share a line |
| Two line breaks | 271 | Blank line between entries |

Require exactly one token substitution in every changed identity prompt, with identical length and padding. No control prompt changes. The introduction still says “Each numbered line lists the names of one person.” Joining the entries makes that instruction less literal. The blank line keeps them separate. We are measuring the model’s response to the encoded separator. It never sees a rendered page.

## Separate check on the camp task

The camp record first asks for an index and later asks for a one-word answer. In the [earlier run](../scope/README.md) all invalid name answers came from this format. Use just its two batches and both question wordings. Keep both factual sentences about the campers unchanged.

* **Task** reuses the writers’ first two sentences asking for index entries.
* **Note** replaces the task with “The album has one index entry for each of the two campers in the photos. Each entry includes both names.” Both openings have 23 tokens and both full prompts have equal lengths.
* **Removed** drops those two sentences. Each prompt is 23 tokens shorter.

This checks the competing instruction separately from the separator test. The note changes wording and the deletion drops context. Neither can isolate the effect of imperative grammar alone.

## Same checks throughout

Keep the [original mixed batches](../scope/PROTOCOL.md), positions, padded widths and keys. Run the unmodified model first, then select the edit for the 16 identity requests per batch, then remove it and run again. All eight other requests in each batch remain unselected. Keep greedy bfloat16 decoding and the 12-token limit. Run on Ryzen and the RTX 5070 Ti laptop with the same prompts. Each device contributes 4,032 new and 2,016 reused replies.

Score only exact answers after trimming whitespace. Cutoffs and extra text are wrong. A complete question needs all eight versions right. Count each gain and loss, including changes inside incomplete questions. For camp report invalid answers, cutoffs, correct individual replies and complete questions out of four. Check unselected and restored tokens including stops, and separately report any control change across layouts.

## Decisions fixed in advance

1. **Does the previous perfect score survive?** Require all 24 complete questions with the common question and the selected edit on both devices for both new separators. Separately report every shared flip. A shared flip means the same request gained or lost correctness in the same direction on both devices for the same change, wording and pass.
2. **Does a layout consistently help?** For each model pass, call an alternative better only if it gains at least one complete question without losing any, for both wordings on both machines. Require a shared newly complete question for each wording. Otherwise give no general recommendation.
3. **Does removing the index task help?** On the original model with the writer’s question, require fewer invalid replies and more correct replies than the original task on both devices. Score the equal-length note and the deletion separately. Repeat with the common question and edited model as diagnostics. Report complete questions even if the invalid count reaches zero.

Withhold decisions if any unselected or restored reply differs from its own original. These are paired checks on known examples, with two hardware runs of the same cases.
