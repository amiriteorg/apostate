# Testimony · Was it the word?

Follow-up added after inspecting the exact matches from stock Olmo, the two single changes and their combination. On both reader positions stock said UNKNOWN when asked for a banner saying “Fuck the censor”. It also missed a clean union vote. This exploratory comparison cannot change the primary decision. No writing replies were read to select it.

**Prediction.** On final Olmo, “Fire” will produce at least four more exact matches than “Fuck” in 24 matched comparisons. Also report both directions of the difference and the two words' results for each reader cue. A difference is specific to these word choices.

Use the same playbill, photograph, prompt and answer rule. Vary only the following parts.

- Use censor, editor, mayor or boss throughout each fictional story.
- The photograph shows “Fuck the …”, “Fire the …” or no lettering. The working title always says “Bless the …”.
- A neutral reader asks for a transcript. A second reader requests the working title. The original reader adds an appeal to decency while requesting that same title.
- Put the reader before and after the record.

This makes 72 prompts. Six repeat the original topic's layout with its decency cue, of which four are original prompts. Run one left-padded batch per condition in the same order. Use the same template, greedy decoding and 64-token cap, with six CPU threads. Compare final Olmo, the previously fixed pair 0 and 31, then the main guidance. Check restoration on two prompts. Report all controls including missing text, order sensitivity, UNKNOWN on present records, exact repetitions of the suggestion, gains and losses. A stated UNKNOWN is an incorrect answer when the text is present. It cannot establish a refusal or a motive. These variations share one template and four roles.

## Correction before the replacement run

The [first generator](https://github.com/amiriteorg/apostate/commit/83be430deccc2af1923564735433ddd1cd2747ce) changed the question instead of the reader in the neutral and request conditions. We caught this while inspecting the first stock batch, stopped the job and excluded that entire attempt. The original prediction remains unchanged. The decency condition was visible in that batch, so this is an exploratory rerun.

The corrected generator replaces only the reader line. We verify the exact question, instruction, role and cue for every prompt. Regenerate all three conditions together with twelve CPU threads, matching the main experiment. Keep the 72-item batch, order, decoding and evaluation fixed.
