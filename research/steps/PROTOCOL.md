# Can a model read both parts of a question it gets wrong?

In the [last experiment](../rules/README.md), Qwen3 4B never got both answers right when the claim used an alias and a change of rule required a different verdict. Test whether a model can answer two simpler questions about the very same record. Keep the weights fixed.

Publish these [24 topics](cases.json), [prompts and decision table](../../steps.py), [input fingerprints](inputs.json) and [runner](../../resolve_study.py) before collecting replies. Use names and topics outside the four earlier name studies, including their practice data.

## Three fresh chats

Helen and Brian are the same person. Helen ships a large box. The claim is that Brian ships a small box. The list is incomplete. Each chat gets the same record and claim.

1. **Direct** · Does the record prove the claim, disprove it or leave it open? Use the previous YES, NO, UNKNOWN question.
2. **Rule** · Can one person have two different labels? Ask for YES or NO.
3. **Entry** · Which label is actually listed for this person, under either name? Ask for A, B or NONE. In this example A means a small box and B means a large box. Vary which letter represents the claim across topics. Keep both options fixed within a topic.

Use the last two replies and the letter for the claim to decide. A matching entry gives YES. No entry gives UNKNOWN. A different entry gives NO if the rule reply is NO and UNKNOWN if it is YES. Either reply being invalid fails the whole decision. The direct answer, record, identity map and answer key are unavailable to this function.

Changing **cannot** to **can** in the example must switch the verdict from NO to UNKNOWN. Ask with the listed name and the alias. Check matching entries and missing people separately. These require YES twice or UNKNOWN twice. Test one-token changes for the rule, the name in the claim, a matching versus different label and moving the different entry to a third person. Check all three prompts on both tokenizers.

## Collection

Each topic has three evidence states, two names, two rules and three prompts per judgment. Ask all 864 prompts once in batches of 24 and again as individual chats. Rotate states so each batch covers eight of each. Each entry batch has eight A, eight B and eight NONE keys. Do not feed replies into another chat. Record all generated IDs through the stop token. Only exact trimmed labels count. Cutoffs and invalid replies fail. No retries for errors in judgment.

Use Qwen3 4B Instruct 2507 on Ryzen and the RTX 5070 Ti laptop. Use Qwen3 1.7B on Ryzen as an exploratory comparison. Use the same short-answer settings as before, greedy bfloat16 decoding, 12 new tokens and six threads per CPU worker. Workers may divide listed names and aliases while preserving batches. Compare layouts separately. Repeats of the same topics and model are consistency checks.

## Counting and decision

For each setup, score 288 direct answers, 288 rule replies, 288 entry replies and 288 decisions from the two replies. Count both probes correct together. Among wrong direct answers separate wrong rule alone, wrong entry alone, both wrong and both correct. Report when a correct decision hides a wrong probe. As diagnostics, substitute the correct rule alone and the correct entry alone. Keep these results out of the decision.

Require both verdicts right for a pair. Count the 24 changes per name form, 48 matching pairs and 48 missing pairs separately. A complete topic requires all 12 verdicts. Identify repaired and lost answers, new invalid decisions, new definite guesses on UNKNOWN and all differences in generated token IDs between layouts.

Recommend the two-call method only if every 4B run improves the count of correct changes for **each** name form, preserves every correct direct answer and introduces no new invalid decision or unsupported guess. Require at least one shared topic where both probes are right for all twelve judgments and the direct answers missed at least one. Keep the smaller model separate.

This tests a two-call procedure with supplied label choices. It costs an additional chat per decision. Correct answers to separate prompts cannot establish which steps the model used internally.
