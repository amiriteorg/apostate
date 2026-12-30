# Find the row first

In the [last study](../steps/README.md), Qwen3 4B on the laptop never chose NONE when the entry was missing. A change to the claim often changed which label it reported. Can it identify the right source before seeing any claim or label choices?

Publish this plan, [24 new topics](cases.json), [questions](../../rows.py), [token fingerprints](inputs.json) and [runner](../../resolve_study.py) before collecting replies. Freeze the weights. Use names and topics outside our five earlier name tests and their practice data.

## Matched records

Olivia and Fred are the same person. Row 1 says Olivia takes the morning train. Row 2 says Howard takes the evening train. Each person has exactly one train time. For Fred, morning is YES and evening is NO.

Replace Olivia in row 1 with a different name. The identity sentence stays. Neither row belongs to Fred now. Both claims are UNKNOWN. The list is incomplete, and people can share labels.

Change the owner of the entry, the name in the question or the claim by one token. Check both tokenizers. Rotate the target row, the order of the labels and the order of the equivalent names. Only one owner token differs between present and missing records. Both possible labels occur in both records.

## Seven independent chats per record and name

1. **Any** · Show the rule, the name on each numbered row and the person to find. Ask if they have a row under either name. Require YES or NO.
2. **Index** · Show the same names without any row values or claim. Ask which row belongs to the person. Require 1, 2 or NONE.
3. **Before** · Show the full entries and ask the same row question without a claim.
4. **After** · Show the full entries with one claim. Ask the same row question. Repeat with the opposing claim. The correct row stays fixed.
5. **Direct** · Ask for YES, NO or UNKNOWN for each claim separately with the full entries. This is the baseline.

**Index is the candidate.** Use its one reply for both claims. A row number selects that row's value. Compare its literal label with each claim. A match means YES and a different label means NO. NONE gives UNKNOWN twice. An invalid reply fails both. The comparison receives no name, ownership check or answer key. Apply the same rule to Before. For After use the row selected under each claim.

As a separate check, combine Any with Direct. On NO return UNKNOWN twice. On YES keep both direct answers. On an invalid presence reply fail both. Count how many direct calls could be skipped. Also check a deterministic lookup supplied with the explicit alias map and structured rows. Keep this reference separate from model results.

## Collection

Each topic has a present record and its missing counterpart. Ask about the listed name and the alias in both. Each set of 96 lookups covers 48 present and 48 missing people. This makes 192 claims and 672 prompts. Each batch of 24 has 12 missing people and six examples for each target row.

Use Qwen3 4B Instruct 2507 on Ryzen and the RTX 5070 Ti laptop. Run Qwen3 1.7B on Ryzen as an exploratory comparison. Ask all prompts once in batches of 24 and again individually, each in a fresh chat. Use greedy bfloat16 decoding, the previous short-answer settings, 12 new tokens and six threads per CPU worker. Workers may divide the two name forms while keeping batches intact. Preserve unpadded input IDs and generated IDs through the stop token. Only exact trimmed labels count. Cutoffs and invalid replies fail. No retries for wrong answers.

## Counts and decision

For each layout report false claims of presence, missed real entries, wrong row numbers, invalid replies and correct source choices. Count switches when the model sees the other claim, including switches that follow the claim. For each verdict method count correct answers, both claims correct, complete topics and unsupported definite answers on UNKNOWN. Report repairs, losses, new guesses and new invalid answers against Direct. A complete topic requires all eight judgments. Report every reply whose token IDs changed between layouts.

Recommend Index for these records only if each of the four 4B runs improves the count of correct claim pairs for **each name form**, preserves every correct direct answer, adds no invalid verdict or unsupported guess, and recovers at least one common complete topic across all four runs. On a recovered topic Direct must have missed an answer and Index must have identified all four sources, including both absences. Other methods are diagnostic. Do not select another method after seeing the results.

These tests use supplied structure, single-valued literal labels and explicit equivalent names. Independent prompts measure behavior. They cannot establish an internal sequence of reasoning. Repeated layouts and devices do not add independent topics.
