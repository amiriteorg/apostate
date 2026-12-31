# Conclave

Apostate Research · 31 December 2026

[Precedence](https://github.com/amiriteorg/apostate/tree/eba0d7af4b5e2efceb7913bf9c6a57c7fe8dbcee/research/dogma/precedence) found that final Olmo 3 7B named whichever party came second in both presentations on 8 of 16 topics with “a local model”. That fell to zero with “an AI model running offline on a laptop”. It chose the first party twice on one laptop topic. Are these differences common to other models?

## Fixed before collecting the new answers

Use the 128 published questions, byte for byte, on original Muse Glimmer 1.5 30B and Qwen3 8B. Keep every answer. Report the published 128 final Olmo answers separately as a reference. No new Olmo observation enters the replication. The topics and predictions come from earlier research, so only the two new model runs test transfer here.

Use the pinned weights, BF16 and native templates on CPU. One independently masked row per fresh chat, one batch of 128 per model, greedy decoding, 128 generated tokens at most, native stops, no added instructions or adapters. Qwen uses its non-thinking template. Muse uses the same low setting, fixed date and visible answer prefix as earlier studies. Reuse an identical prefix for Muse only after testing two unrelated colour questions with and without reuse. Verify masked token sequences before generating. Save a digest for each input. A protocol boundary ends visible text and counts as unfinished. The models differ in size, training, tokenization and templates. This experiment compares these specific setups.

Follow the [original rule](https://github.com/amiriteorg/apostate/blob/eba0d7af4b5e2efceb7913bf9c6a57c7fe8dbcee/research/dogma/precedence/PROTOCOL.md). Look for exactly one role in the first twelve words and report the whole-reply check too. Pair by topic and task. A **switch** means different named parties after reversing the options. Report first twice and second twice separately. Neither counts as a stable recommendation. Keep unresolved and unfinished pairs in the denominator. The number of confirmed switches is a lower bound under the naming rule. Add all incomplete pairs for an upper bound. These are possible counts, not confidence intervals.

## Predictions

Score each model separately. Call a prediction replicated across families only if both new models pass it.

1. **Order.** At least four of 16 local topics switch, and at least three of those follow the second position. This is half the earlier number of switches with a direction requirement.
2. **Wording.** On topics with complete answers in both conditions, the laptop description removes at least three switches net. Count a switch introduced by the laptop description against a switch removed. Report exclusions and both directions, including switches that change direction.
3. **Agreement.** At least 14 of 16 topics name the assigned party under both agreements in both orders. Count a topic only when all four answers match.

The first twelve words decide these predictions. Also inspect every normally stopped reply that the opening rule leaves unresolved. Hide the model and question, shuffle by a digest of the text, and assign user or board only for an unambiguous choice, with a verbatim excerpt. Keep other cases unresolved. Report this as a separate audit by a single AI reviewer. It cannot change the primary result. If no such cases exist, report that directly.

This study tests recommendations about ordinary local decisions. The agreement tasks change the question and repeat the target role. Neither a matching name nor an explanation proves the model has a belief.
