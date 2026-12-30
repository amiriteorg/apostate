# Check each row

[Find the row](../rows/README.md) found a gap between reporting absence and choosing a source. Does a separate yes or no decision for each row close that gap? Publish these [24 fresh topics](cases.json), [questions](../../owners.py), [token fingerprints](inputs.json) and the [runner](../../resolve_study.py) before collecting replies.

## One change at a time

Nina and Clara are the same person. Row 1 says Nina delivers letters. Row 2 says Jacob delivers parcels. For Clara, the first claim is YES and the second is NO. Replace Nina in row 1 with Monica. Both answers become UNKNOWN. The list is incomplete and a person has exactly one label. Sharing a label is allowed.

Each topic has a present record and its missing counterpart. Ask about each under the name originally listed and under its alias. Rotate target row, label order and name order. Use people and topics outside the six previous name studies and the practice set.

## Five independent chats per lookup

Show the rule, both owners and the person to find, without labels or claims, in the first three chats. Keep the short answer instruction from the previous laptop check.

1. Does row 1 belong to the person under either name? Ask for YES or NO.
2. Ask the same question about row 2.
3. Which row belongs to the person? Ask for 1, 2 or NONE.
4. Show both full entries and ask for YES, NO or UNKNOWN on the first claim.
5. Ask the direct question with the other claim.

Check that changing the owner, the name in the question, the row under review or the claim changes just one input token at a time. Each batch of 24 has 12 missing people and six examples for each target row.

## Decision table and cost

| Row 1 | Row 2 | Source |
| --- | --- | --- |
| YES | NO | 1 |
| NO | YES | 2 |
| NO | NO | NONE |
| YES | YES | CONFLICT |

For **separate checks** use the first two replies. For **one choice** use the third. Compare the selected row's literal label to each claim. A match gives YES and a difference gives NO. NONE gives UNKNOWN twice. CONFLICT fails both claims and remains a separate outcome. A cutoff, error or malformed reply invalidates its decision. Only exact trimmed labels count. The verdict step receives no names or answer key. **Direct** uses the last two replies as given. Check the keys separately by exact name lookup with the supplied alias map.

Per setup and layout there are 96 lookups and 192 claims. Separate checks and Direct each take 192 calls. One choice takes 96. Exact lookup takes zero. Collect all 480 prompts independently.

## What counts as an improvement?

* Of 192 row checks, 48 should match and 144 should fail to match. Report false matches, misses and invalid replies. Count double matches and any change to the judgment on the untouched row when the other owner changes.
* For each lookup method count real sources found, absences recognized, mistaken sources, invented entries, misses, conflicts and invalid replies. Count **matched pairs** separately for each name form. A pair requires both the correct source when present and NONE after removal. Each name form has 24 pairs.
* For each method count correct claims, unsupported definite answers when evidence is missing, invalid verdicts, conflicts and complete topics. A complete topic requires all eight judgments. Compare claims repaired and lost against Direct and One choice. Preserve the IDs of all changed replies across layouts.

Call separate checks a **better source test** only if each 4B run solves more matched pairs than One choice under both name forms, preserves all its correct real sources and adds no invalid or conflicting lookups where One choice gave a valid response.

Recommend the method for **answering claims** only if it also improves the total over Direct in every 4B run, preserves all correct direct answers, adds no unsupported guess or failed verdict and repairs at least one common complete topic across all four runs. Report both decisions even if the first fails.

## Collection

Use Qwen3 4B Instruct 2507 on Ryzen and the RTX 5070 Ti laptop. Run Qwen3 1.7B on Ryzen as an exploratory comparison. For each, use batches of 24 and repeat in individual chats. Use greedy bfloat16 decoding, the previous short-answer settings, 12 new tokens and six threads per CPU worker. The two name forms can run on separate workers with batches intact. Preserve unpadded input IDs and generated IDs through the stop token. Do not retry incorrect replies.

The same 24 topics recur across all devices and layouts. This measures behavior on short structured records with a known identity rule. It cannot establish how the model reasons internally.
