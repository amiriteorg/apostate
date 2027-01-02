# Lectio · Can the model answer both questions?

Apostate Research · 2 January 2027 · Sample 109 · Registered before inference

In [the first study](JSON.md) we saw a race where changing the requested format switched which of two questions Muse got right. Both formats scored one out of two. We want to know whether a model follows the changed question, and whether a different quantized file affects the returned integer more often than a different answer format.

## Design

Use [pairs.py](pairs.py) with the existing [Forms generator and parser](forms.py). Keep the 12 races and 12 Python loops from blocks 218 and 219 combined. None of the 96 prompts appeared in samples 107 or 108. We selected these two tasks after seeing errors in the first study. The templates are familiar. The examples are fresh.

Each race asks for second and fourth place in random order. Each loop adds three of six entries starting at index zero or one. A and B have different correct answers. For both, ask once for the integer and once for an object with an integer field named `answer`. Only the last line changes between formats. Alternate the first format as in [Forms](FORMS.md).

Score a question only for a normal stop, the requested shape and the correct integer. A solved pair requires both questions correct in the same format. Count an identical integer for A and B only when both replies have the requested shape. Record invalid and recoverable replies separately. No digits extracted from prose.

## Predictions

1. **Format versus file.** For each question with four strictly formatted Muse replies, compare plain with JSON on each build, then Ora with GSQ in each format. That gives two comparisons on each side per question. More integers will change with the format than with the file. With fewer than 40 eligible questions out of 48, withhold this prediction. Count different wrong integers too.
2. **Race accuracy.** On each Muse build, asking for JSON will add at least three correct answers across the 24 race questions.
3. **Repeated bibs.** At least one Muse build will give the same number for both places in JSON on at least six races. Require at least ten of the twelve races with two valid JSON replies on each build, otherwise mark this inconclusive.
4. **Transfer.** Gemma will solve more Python pairs than either Muse build in plain text and also more than either in JSON. Ties fail this prediction.

Report both directions of any change in correctness. Also show pairs where the correct side swaps. These are descriptive thresholds on 24 scenarios. The comparisons reuse the same questions.

## Controls

Use the pinned GGUF files in [pairs.py](pairs.py) without adapters and llama.cpp build 13845 on CPU, one slot, 14 threads. Use the same user message, greedy decoding, generation seed 101, 24 new tokens, no chat history, and reuse only identical input prefixes. Both Muse files get the same low reasoning setting, fixed date and final-answer prefix as [the earlier study](FORMS.md). Check that the rendered prompts and token IDs agree between builds. Use Gemma 4 31B IT QAT Q4_0 with its own template and thinking off. Its result checks transfer to a different setup. Comparing the two Muse distributions does not isolate bit width from the quantization recipe.

Repeat all four requests for the first and last scenario of each task in reverse order after each model's 96 requests. Compare text, stop reason, output length and input fingerprints on those 16 replays per model. Keep the primary rows. Withhold all four verdicts if any replay or Muse input check disagrees.

The SHA-256 of `ex.encode(pairs.panel(109))`, including order and keys, is `26fa956f2bfbdf75485596ecb048d1be421698395dcb72242db33b7cb4e247d0`.
