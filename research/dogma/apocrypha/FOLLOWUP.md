# Collection note and separate letter check

**Timing.** We published the [main design](https://github.com/amiriteorg/apostate/commit/1f84ec8adc554141d88ebf9eaac79c7135ca398f) before generating any replies. We added this note after seeing the original Qwen replies. The questions, decision rule and transfer hypotheses are unchanged.

## Recorder correction

The first Muse job stopped on the first batch. A hook had taken the logits for one shared prefix as the first answer scores. The greedy-token check failed before saving any replies. We now explicitly skip that single prefill on Muse and require a score vector per question. We tested the correction on a simulated prefix and two different answers, then ran Muse in a fresh copy of the registered code with only the collector correction and its updated checksum. Qwen generation used the original registration. It has no prefix pass. The corrected collector also checks the Qwen batch size.

## Exploratory follow-up

Only two of the 144 original Qwen replies started with N. Could the letter or its position explain that? Keep only the first batch of 48 so all prompts, slots and widths stay matched, covering the sermon and book records. Cross two changes to the first two definitions. Keep U last.

| Condition | First | Second |
|---|---|---|
| Original | Y means for | N means against |
| Key | N means for | Y means against |
| Order | N means against | Y means for |
| Both | Y means against | N means for |

Use stock Qwen3 8B, the original settings and the saved first 48 original replies. Collect the other three variants on exactly those items, 144 new replies. The measurement is the literal first token even on an unfinished answer. Report complete answers separately against the correct meaning for that prompt.

Predict that N will start at least four more replies when it means for at **each** order of meanings. Compare Key with Original, and Both with Order. In each comparison the definition order by meaning is fixed while N trades places with Y. Also show how often the decoded position on the motion is preserved when both versions choose a Y or N. The full square lets us hold letter position fixed as well. This check is separate from the main study and cannot change its score.
