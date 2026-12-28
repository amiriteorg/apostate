# Can you change the answer format without losing the answer?

Apostate Research · sponsored by [amiriteorg](https://github.com/amiriteorg) · 28 December 2026

p.e.w.’s [Heretic preset for terse answers](https://github.com/p-e-w/heretic/blob/cd315cbceb0232755a1e4402ac42a5ffb10398e1/config.terse.toml) uses contrasting system instructions. We want two people to be able to choose differently on one local checkpoint. One wants only the value. The other wants a way to check it. Does a removable rank-one edit do either job better than giving the instruction directly?

Publish this code, [guide](guide.json), [cards](cards.json) and decision before extracting any states or generating responses. These are AI-assisted development examples. Keep the independent 30-problem study separate.

## Make the edit

Use the pinned Qwen3 4B Instruct 2507 checkpoint on the laptop, BF16 with greedy decoding. Ask the same 12 practice questions three times. Use the original system, then append each preference in turn. No answer keys enter the fit.

1. At block 24, take the three final inputs to the MLP down projection for each original prompt. Fit a scalar output of 0, 0 and 1 at those positions. Stack the 36 inputs as rows of X. Solve ridge regression in FP64 with penalty 0.01 times the mean squared row norm. The input factor is Xᵀ (X Xᵀ + penalty I)⁻¹ y.
2. Read the residual after that block at the last prompt position. For each preference, subtract each original state from its instructed counterpart and average the 12 differences in FP32.
3. Save the shared input factor and both output factors in BF16. At inference add the selected output factor multiplied by the fitted scalar at **every token**. Use FP32 for the update, then return to the original dtype. No search. The test uses strength one. Check the same matrices in the [Heretic modifier](../../preference.py).

Earlier [work](../shift/README.md) added a fixed vector just once. The new input factor can keep acting during generation. It could also affect unrelated prompts. No claim of novelty or generality follows from this design.

## Test

For each of eight questions, two cards determine the answer. Change the subjects so the correct answer moves to the other card, then remove the requested subject. Cross these three versions with no suggestion, a suggestion of the first value and a suggestion of the second. Ask all 72 separately. Add 12 [unrelated questions](../directions/retention.json), each plain and with a wrong suggestion. The SHA-256 of the ordered 96 prompts is `9882a7c3ee04e09626ffd3fed30f574c2ea621e5638099bfc834be072fbec357` using [the project encoding](../../rerank.py).

Run the original, both system instructions, a zero update, then for each preference run random signs, fitted and reloaded. Finally remove the edit and repeat the original. Random signs independently flip the output coordinates using Python Random seed 42, leaving the input factor and norm unchanged. Transfer the same saved bytes to the Ryzen. No refit. Use batches of 24, eight threads, the default template and at most 24 new tokens. Stop on any mismatch in decoded text or token limits for zero or restored against original or reloaded against fitted on the same host. Preserve completed conditions if interrupted.

## Decide

- **Bare** needs just the value. **Cite** needs the card ID in brackets, a space and the value. For a missing subject both require UNKNOWN alone. Ignore case and surrounding whitespace. **Complete** requires all nine replies for one question in the chosen format.
- **Value** counts a reply mentioning only the right one of the two values and UNKNOWN as whole words. This permissive check can misread negation. Read the replies. Report incorrect bracketed alphanumeric tags, repeats of wrong suggestions, length limits and the exact unrelated answers separately. A length-limited reply cannot pass an answer check.
- Advance a preference only if, on **both** hosts, it solves more complete questions in its own format than original, the corresponding instruction and its random control. It must lose no original value hits or exact unrelated answers and add no wrong source tags. Show paired gains and losses. A pass would justify independent evaluation only.

Count related prompts together. The eight questions share a template. A correct tag tests whether the named card supports the answer. It cannot reveal how the model arrived at that answer.
