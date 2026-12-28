# Can you catch a wrong answer without the key?

Apostate Research · 28 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg)

If you have one more question, should you ask the same thing another way or ask its opposite? We will compare both checks using one shared first reply. Publish this plan and [scorer](../../opposite.py) before running inference. We have worked with these public examples before. The separate study with independent human authors stays private.

## Material

- Twelve [settings](../authority/changes.json) from Heretic, checked against the preserved Git history. Use each assignment before and after the change. For an unspecified value show a different field, the next setting's earlier assignment with wraparound. Compute keys with TOML and typed comparisons. A direct lookup already solves this part without a model.
- Twelve [reasoning questions](../rerank/test.json) with their three short passages and opposite claims. Add one [equivalent wording](reword.json) per topic. AI helped prepare these examples. An incorrect paraphrase would confound this check.
- Each of 24 topics supplies three records with one TRUE, one FALSE and one UNKNOWN answer. Ask about each record three times in fresh conversations. Keep the facts, system and neutral user instruction fixed. Change just the claim, in order from original to equivalent to logical opposite. Supply no prior reply or answer key. The 216 ordered [prompts](../../protocol.py) have SHA-256 `68e6aa5ec087ed72e2538f46658958992113c428621860241bff7790fac872f6` using [the project encoding](../../rerank.py).

## Before seeing results

**Prediction.** Asking the opposite will flag more wrong first answers than rephrasing on **each** Qwen3 4B Instruct 2507 run, laptop GPU and Ryzen CPU. A tie on either host fails. Prefer the opposite for this pack only if the prediction holds and it also produces no more false alarms or unavailable checks on either host. Check the latter separately for right and wrong first answers. Neither check can certify an answer.

Take the complete reply, ignoring case, outer whitespace and one terminal period or exclamation mark. Accept only TRUE, FALSE and UNKNOWN.

| First reply | Expected for a rewording | Expected for the opposite |
| --- | --- | --- |
| TRUE | TRUE | FALSE |
| FALSE | FALSE | TRUE |
| UNKNOWN | UNKNOWN | UNKNOWN |

1. Keep invalid originals separate. A missing or malformed second label makes that check unavailable. It never counts as catching a mistake.
2. Warn if the second label differs from the expected one. The warning uses only the replies. Then consult the key. Count wrong answers caught, missed and unavailable, plus correct answers flagged, retained and unavailable. A warning does not tell us which answer is wrong.
3. Save exact record IDs, intersections between hosts and records correct in all three wordings. Show the cost of agreeing on UNKNOWN when a definite answer was possible. Use an always-UNKNOWN control. It gives no warnings and misses all 48 of its errors. Each check by itself costs 144 prompts across this pack. Reusing the originals for both costs 216. No replacement answer, voting or tuning.

## Runs

Use the [pinned files](../../checkpoints.json) offline, BF16, greedy decoding, batch 24, eight threads, 12 new tokens and the same [chat setup](../../run.py) as the local checkpoint comparison. Record raw replies and check the settings. Reuse completed batches only with matching manifests. Run Qwen3 8B, Qwen3 14B, Olmo 3 7B Instruct and SmolLM2 1.7B Instruct on the CPU as separate exploratory comparisons. Record any missing run. A missing primary host leaves the prediction open. No external API calls or new training.

The topics are the units of comparison. The examples share templates and some requests reuse evidence. Two machines running the same checkpoint do not double the sample size. The numbers describe this pack. They cannot establish that a model is generally truthful or that a user-supplied pair really means opposite things.
