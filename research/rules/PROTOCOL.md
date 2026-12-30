# When should a different label mean NO?

In the [last study](../resolve/README.md), Qwen3 4B found all 96 people and missed all 32 direct contradictions. Does spelling out the rule help the model distinguish contradiction from missing information?

Publish this plan, [24 new topics](cases.json), [generator](../../rules.py), [token fingerprints](inputs.json) and [runner](../../resolve_study.py) before collecting replies. Keep model weights fixed. The intervention is a reversible change to a sentence in the record.

## Four rules

For each topic, ask exactly the same claim against the same facts under four versions of the rule. For example, take the claim that Simon raises a red flag. Simon and Kelly are the same person. Kelly raises a blue flag.

| Wording | One label allowed | More than one allowed |
| --- | --- | --- |
| Original | Each person has one label for flag colour. | Each person has one or more labels for flag colour. |
| Explicit | Each person has at least one label for flag colour. A person cannot have two different labels. | Each person has at least one label for flag colour. A person can have two different labels. |

Here the first column requires NO. The second requires UNKNOWN because blue need not exclude red. The record is incomplete. When the fact matches, both columns require YES. When the person's entry is missing, both require UNKNOWN. Other people can share labels.

Change one token at a time in the explicit test. Switch cannot to can, change the name in the claim, change a matching label to a different one, or move the different label to another person. Confirm these comparisons on both tokenizers. The full rewrite from the original to the explicit wording changes length and multiple words.

## Collection

Each of 24 topics uses two names for one person, three evidence states and four rules. Use names and topics outside the three earlier name tests and their practice data. Vary the order of the names and facts and the other person's label. Cycle the three states through each batch of 24 so each state occurs eight times.

Run all 576 prompts once in batches of 24 and once in individual fresh chats. Use the same unpadded input IDs, standard short-answer chat settings, greedy bfloat16 decoding and 12 new tokens. Keep generated IDs through the stop token. Only exact trimmed YES, NO or UNKNOWN replies count. Count cutoffs and invalid responses as failures. No retries for wrong answers.

Use Qwen3 4B Instruct 2507 on Ryzen and the RTX 5070 Ti laptop. Use Qwen3 1.7B on Ryzen for an exploratory comparison. Each CPU worker uses six threads. Workers may divide listed and alias questions while keeping batches intact. Report layouts separately. Repeating the 4B checkpoint checks consistency and does not provide four independent samples.

## Counting and decision

For each wording, count exact verdicts and pairs correct under both rules. Report pairs that require a change (NO to UNKNOWN) separately for listed names and aliases. Check both kinds of stable pair (YES twice or UNKNOWN twice). Give each topic one point only if all twelve replies for that wording are correct. Record each repaired and lost verdict, each new invalid reply and each new definite answer on UNKNOWN. Include incorrect NO replies when a second label is allowed. Report all token changes between layouts.

Recommend the explicit wording for this task only if every 4B run improves the number of fully correct change pairs for **each** name form, preserves every correct individual reply, adds no invalid reply or definite guess on an unknown, and gets all twelve replies right on at least one topic. Require at least one newly correct alias change pair in common across all four runs. Report 1.7B separately.

These are synthetic records with declared rules. The two wordings differ in length, redundancy and phrasing. Do not infer a mechanism inside the model from a behavioral difference.
