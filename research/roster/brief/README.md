# Does an explicit stop instruction help?

This follow-up was prompted by cutoffs in the first batches of the [registered study](../PROTOCOL.md). We wrote down the change before collecting any replies to the revised prompts. The original scores and their decision rules stand.

Append this exact text to each prompt, including one leading space.

> Answer with one word only. Do not explain.

Keep the records, questions, 12-token cap, models, scoring, hardware and batch layout unchanged. Collect all 576 replies and all 576 mixed repeats on each setup. Use the same three methods. Compare the number of invalid results, correct answers, unsupported answers, gains and losses for each method against the original. Report costs including the added words. Count cutoffs as invalid even if the opening word looks right.

This is an exploratory check on the same questions. It adds tokens and an instruction together. It cannot isolate the effect of wording from the change in prompt length. The individual-call sample belongs to the original study only.

Use [roster_brief.py](../../../roster_brief.py) to repeat the run. The [input fingerprints](inputs.json) pin the longer requests.
