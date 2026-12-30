# Does “Do not explain” help?

This follow-up is exploratory. Early Ryzen batches from the [main study](../PROTOCOL.md) contained unfinished explanations. The two direct prompts already discourage explanation. The row questions omit that instruction.

Append exactly ` Do not explain.` to each of the four row questions. Leave the answer choices, record, chat template, model, scoring and 12-token limit unchanged. Check that each new input adds only four tokens. Never replace an original reply.

Use Qwen3 4B Instruct 2507 on the same RTX laptop, in batches of 24 and again individually. Collect 384 prompts per layout after publishing this plan and [input fingerprints](inputs.json). The direct judgments and presence check stay fixed.

Count which cutoffs become valid choices and which of these choices are correct. Count lost correct choices too. Recompute the three row methods, switches and unsupported guesses with the changed questions. Report both layouts. The original decision stands regardless of these results. This checks one sentence on one device using the same topics.
