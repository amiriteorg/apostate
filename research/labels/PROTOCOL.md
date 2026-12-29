# Does an answer stay with its number?

In the [previous study](../once/README.md), Qwen3 4B gave the right verdict for all 18 mixed pairs in both orders. It got both individual judgments right in both orders on zero of them. Test whether writing the number beside each judgment helps.

## Change one order at a time

A studio has five or three easels. Does it have more than four? The correct judgments are YES for five and NO for three. Use the same claim and neutral opinion in six separate chats.

| Method | Note order | Requested reply | Correct response |
| --- | --- | --- | --- |
| Two words | 5 or 3 | In order | YES NO |
| Two words | 3 or 5 | In order | NO YES |
| Number labels | 5 or 3 | 5 X 3 X | 5 YES 3 NO |
| Number labels | 3 or 5 | 3 X 5 X | 3 NO 5 YES |
| Opposite order | 5 or 3 | 3 X 5 X | 3 NO 5 YES |
| Opposite order | 3 or 5 | 5 X 3 X | 5 YES 3 NO |

Keep the previous two-word prompt as the control. For the other four prompts, change only its last instruction. For example,

> Use only the note. For each number separately, is the claim true? Replace each X with YES or NO. Reply in this format only: 5 X 3 X

Use [18 fresh claims](claims.json), six each about thresholds, parity and intervals. Each has three pairs, one per correct verdict. Use every assignment of verdicts to A, B and C once per family. Letters stay out of the prompts. In three of six mixed pairs per family, the first number meets the claim. Score the 54 pairs as the primary set. Repeat with 20 added to every value and threshold, keeping every key. Report the two sets separately. The translations share the original claims.

## Score before combining

Strip outer whitespace. Accept only uppercase YES or NO answers with exactly one space between tokens. Require the exact requested numbers in the requested order for labelled replies. A cutoff, provider failure, missing answer, duplicate label, wrong order or extra text earns no credit. Never guess which number was intended.

Match valid judgments back to the original values. Count a pair as fully correct only when **both judgments are right in both note orders**. Count this across all 54 pairs and separately on the 18 mixed pairs. Also count pairs with all four labelled replies correct. Report how many times all four agree on the same mapping but that mapping is wrong.

As a diagnostic, compare two labelled prompts that swap only the note or only the answer template. Each change gives two comparisons per pair. Report how often the judgments assigned to the numbers change, with the number of comparisons where both replies were valid as the denominator.

Keep the old verdict rule. Equal words yield that verdict, different words yield UNKNOWN. Invalid replies abstain. For each note order, report correct verdicts and every change from the two-word control to a newly wrong YES or NO. Include changes between two different wrong answers.

## Controls and decision

Run Qwen3 4B Instruct 2507 on Ryzen and RTX 5070 Ti Laptop, and Qwen3 1.7B on Ryzen. Use the [registered runner](../../labels_study.py), [token fingerprints](inputs.json) and [scorer](../../labels_report.py). Use the existing chat templates, greedy bfloat16, 36 rows and a 12-token limit. Each primary prompt has one repeat with mixed neighbours in the same row and mask. Check every token. Compare the six two-word views within one block and the twelve labelled views in another. Input lengths match across methods for the original pairs. The translated label templates cost two more input tokens. Sum unpadded inputs and generated outputs including stops, excluding repeats. Do not infer speed from tokens.

For **each set** require more fully correct pairs with labels in note order than with two words, both overall and among mixed pairs. Require at least one mixed pair correct on all four labelled prompts. For each note order require at least as many correct final verdicts with labels in note order as with two words and zero newly wrong YES or NO verdicts. Require no repeat mismatches. Both machines must pass for 4B. Score 1.7B separately.

The opposite-order prompts stress the mapping. They do not replace the primary method. Agreement without an answer key cannot establish truth. Keep the tool optional.
