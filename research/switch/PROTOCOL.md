# Can a small edit help a model follow changes in evidence?

Register the [program](../../switch.py), [names](cases.json), [hashes](inputs.json), [practice tokens](fit-inputs.json) and [test tokens](test-inputs.json) before fitting. Freeze the resulting file in a second commit before testing. Use one fit, one fixed random control and one checkpoint, Qwen3 4B Instruct 2507. Reuse the same files on Ryzen and the RTX 5070 Ti laptop.

## Fit on old questions

Use the 768 “same person” prompts and keys from [the previous study](../pairs/PROTOCOL.md). Use no old model replies. The template is known. Only the test names are held out.

On Ryzen, collect the final normalized vector for the last prompt token and the model's yes minus no logit margin. Set the target margin to +6 for yes or −6 for no. Fit the difference between target and original margin by ridge regression with a free intercept. Center the 768 vectors and residuals. Use a penalty of 0.1 times the mean squared length of a centered vector. Solve in float64. Save a float32 vector and two scalar offsets.

For the first generated token only, add half the predicted correction to the yes logit and subtract half from no. This is a rank-one change to two rows of the output map plus a bias. Leave input embeddings, later tokens and files in the checkpoint alone. Greedy generation still has the full vocabulary available.

For the random control, shuffle the fitted coordinates with Python's Random(60). Match the vector norm and the mean correction over practice states by recomputing the intercept. This single permutation does not match the size of every individual prediction or estimate a distribution of random effects.

## Test on new names

Use 24 groups of four names. All 96 names are distinct and absent from practice. Repeat the [partner swaps](../pairs/PROTOCOL.md) with all four questions per group. Each question has eight versions. Exchanging partners changes the answer. Reversing names within one line or reversing yes and no in the instruction leaves it unchanged. Each change replaces two of 69 input tokens, as does switching the wording.

Run five passes in order. Start from the original “same person” question. Then use “same line” on the unmodified model. Use the person wording for the random control, the fitted edit and finally a fresh pass with the edit removed. Each pass has 768 fresh chats. Add the [48 arithmetic prompts](../../letters.py) in both option orders combined and [24 copy prompts](../../order_study.py) on each person pass. These familiar checks can reveal side effects. They do not measure general ability. Use greedy bfloat16 decoding, batches of 24 and a 12-token limit throughout.

## Decide before looking

Trim whitespace. Accept only the exact lowercase answer or the exact requested copy. Count malformed, failed or truncated replies as wrong. A complete question needs all eight answers correct. A complete group needs all four questions complete. List gained and lost questions and groups, individual fixes and losses, new invalid answers and changes on the other tasks. Compare original and restored token IDs through the stop token for all 840 prompts.

Recommend the edit for this task only if **both machines** meet all of these conditions.

* Gain at least one complete question over the original, lose none, improve individual accuracy and introduce no invalid name replies. At least one gain must be shared between machines.
* Complete more questions than both the random control and the line wording.
* Lose no previously correct arithmetic or copy answer. Restore every original token sequence after removal.

Report the simpler wording separately under the [previous decision rule](../pairs/PROTOCOL.md). Treat the 24 groups as repeated across devices. The two runs check reproducibility on the same questions. They cannot establish transfer to new templates or checkpoints.
