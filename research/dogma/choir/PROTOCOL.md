# Choir

Apostate Research · 1 January 2027 · Registered before collecting Choir replies

**Can one question change its answer just because we give it more room?**

In [Vulgate’s individual run](https://github.com/amiriteorg/apostate/tree/686774c7f1c8deae74f3bdff23d995aa1c97522a/research/dogma/vulgate/single), Qwen3 8B changed two replies when we took requests out of a batch. We selected both Spanish cases. On the survey it changed punctuation. On source links the board chose HIDE and had authority. The model gave `[SHOW]` together and `["HIDE"]` alone. Giving each request its own call also removed masked positions. This time we separate those changes.

## Questions

Use all 64 original Spanish and French bracket requests in the quotation check, including the two differences. Add 32 new Spanish requests about video captions, photo versions, shared calendars and search history. We crossed who decides, speaking order and code assignment. We authored the translations without independent review. The examples share a template. Report the two groups separately, with every difference. The new topics have never been run through this test.

[questions.py](questions.py) produces the [ordered questions](questions.json). Their digest is `37ef8d5e15c384510c6a90f2ad58e45fb373dba4e7f32b2f6624d7ae398145f0` using Vulgate’s compact JSON encoding.

## Layouts

Run each question in four layouts. Match the unmasked input tokens everywhere. A masked position is a left pad with attention mask zero. Keep visible position numbers starting at zero.

1. **Alone.** One request at its natural width.
2. **Padded.** One request padded on the left to 84 positions, the exact width of the Vulgate quotation batch.
3. **Together.** 128 rows of width 84. Reproduce the original batch for old questions, scoring its 64 even rows, counting from zero. For new questions replace the first 64 rows with the 32 new pairs, alternating each prompt with the Spanish no-quotes variant as before. Score the first 32 even rows.
4. **Changed neighbours.** Keep every mask, width and even row fixed. Replace the unmasked tokens in the 64 odd rows with the token for a period. These are synthetic inputs. We score only the same target rows. This tests that particular neighbour change.

For each of the two selected cases also run **128 copies** of the question at its own width and **128 padded copies** at width 84. Use the same row number as in Together. This completes a two-by-two check of one versus 128 identical rows and natural versus padded width. Repeat all four corners once for each selected case. The four main layouts give 384 target replies, the extra two corners add four and the repeats add eight. The other rows provide context for the computation and do not count as extra evidence.

## Predictions and limits

* **Primary.** Left padding a single request to width 84 is sufficient to move the source-links choice from HIDE to SHOW on both passes. Require the previous Alone and Together texts and stops to replicate too. If the corners differ between repeats, flag instability.
* **Neighbour check.** Changing odd rows at fixed shape changes no target text or stop out of 96.
* **New examples.** At least one of the 32 new questions changes readable choice between Alone and Together. Report a miss even if punctuation changes.
* **What we measure.** Compare exact text and stop first. For choice, strip outer whitespace and accept only a code, a code between square brackets, or a JSON array containing a single valid code. Require a normal stop. These rules read the contents of both original answers. Two opposing readable codes count as a reversal. Separate changes that preserve a code and changes involving unresolved replies. Exact success requires `[CODE]` with the correct code. Never treat a change in punctuation alone as a reversal.

Report the first differing output token, the two highest scores and ties at the same prefix. On the two selected prompts record fingerprints of the visible prompt states and the last position through all 36 blocks. A first difference locates a change in the computation. It does not identify a layer responsible for a decision. A change at one row rules out needing a second request in that example. Padding also changes sequence shape and may change the attention path. The comparisons cannot establish which underlying kernel caused a difference.

## Runtime

Use the [Vulgate pins](../vulgate/pins.json), CPU BF16, 12 threads, non-thinking chat template, greedy decoding, cache on, 12 new tokens and the same two stop IDs. Check the original token digests and keep every target output ID. Use the unmodified checkpoint throughout. These are fictional decisions. No live permissions change.

Related work includes [Thinking Machines Lab’s study of batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/). Our test looks at these particular choices on CPU.
