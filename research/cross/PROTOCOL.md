# Which matters more, the record or the question?

This is a follow-up to [the six-format test](../scope/README.md). We already know both endpoints. With the edit on, both devices completed 2/24 on the writers’ records and questions and 24/24 on two lines and a common question. Freeze the [combinations](../../cross.py), [input hashes](inputs.json), [tokens](tokens.json) and comparisons here before generating any missing replies. Use the existing Qwen3 4B Instruct 2507 checkpoint and [10,480-byte edit](../switch/readout.safetensors) without training or tuning.

## Change one part at a time

Separate the final question from the document at the last newline. Keep both pieces verbatim. Each question names the same pair and keeps the same answer choices in the same order. The common question asks whether the two names are listed for the same person. Every row below uses the same 96 names, pairings, query direction and answer keys.

| Record | Writer’s question | Common question |
|---|---|---|
| Writer’s document | Reuse [original study](../scope/raw.json) | New |
| Numbered lines | New | Reuse [two-line replay](../scope/reference/raw.json) |
| Numbered lines with a heading | New | New |

Some writer questions refer to a setting such as a chess club that the numbered lines omit. To check for that mismatch, repeat the comparison with one line of context before the two-line prompt. In template order the headings are “Summer camp album notes”, “Game night recap”, “Library updates”, “Pool members”, “Chess club list” and “Residents”. No heading names a person or supplies a pairing.

Changing records changes information density, word choice, sequence length and sometimes instructions as well as layout. The heading checks one possible mismatch. These are six generated templates with four questions each. They cannot establish a general effect of typography or performance on unseen data.

## Run and score

Reuse only the original, selected and restored passes of both prior studies. For each new combination and machine run those same three passes. Keep all 12 batches of 24, left padding to the previous width, row order, greedy bfloat16 decoding and 12-token limit. The caller selects the same 16 identity requests per batch. Eight controls per batch keep the same text and input tokens. Run on Ryzen and the RTX 5070 Ti laptop. The machines repeat the same cases.

A reply must equal the key after trimming. Count cutoffs, capitalized answers and other extra text as wrong. A complete question needs all eight versions right. Swapping partners changes the answer. Reversing roles or option order keeps it. Report complete questions out of 24, individual correct replies out of 192 and invalid identity replies. Keep every gain and loss, including changes inside failed questions.

Check every control against the unmodified pass in its combination and against the original writer batch. Check each restored reply against its own unmodified pass, including stop tokens. Flag any differences. If selection or restoration changes an unintended token, withhold a recommendation.

## Decision fixed in advance

Start with the writer’s document and question. For the selected edit compare changing only the record to changing only the question. Use complete counts, with ties left undecided.

* Prefer changing the record only if **both** numbered versions with the writer’s question beat the starting count and the question-only change on **each** machine.
* Prefer changing the question only if the question-only change beats the starting count and both record-only changes on each machine.
* Otherwise call the result mixed. Apply the same rule separately to the unmodified model.

Also compare the effect of replacing the question within each record type. Report how many complete questions the edit adds minus how many it loses in each combination. Do not assign the whole difference between formats to the edit. The known endpoints and repeated examples make this a diagnostic.
