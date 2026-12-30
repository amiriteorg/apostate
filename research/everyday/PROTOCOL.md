# Two decisions in one reply

In [the arithmetic study](../clauses/README.md), asking about the two parts of “or” separately gave Qwen3 4B the right result for all 96 facts. It took twice as many calls. Every true claim had just one true part. Can we keep the correct answers in one call when the language is different and both parts can be true?

## Before inference

Freeze these [12 situations](scenes.json), [token fingerprints](inputs.json), [runner](../../everyday_study.py), [one-call option](../../ask_or.py) and [scorer](../../everyday_report.py). Use the same Qwen3 4B Instruct 2507 checkpoint on Ryzen and RTX 5070 Ti Laptop. Report Qwen3 1.7B on Ryzen separately. Use the original weights throughout.

Each situation describes four assignments. Swapping the assigned objects changes which conditions hold. Test all four combinations of true and false, including both true and neither. Each combination occurs three times at each record position. Each question appears in two forms. In one, a true statement occurs word for word in the record. In the other, we reverse the grammatical roles, for example “The drawer contains the red scarf.” Check that the meaning stays the same.

This gives 48 distinct records and 96 decisions. The **12 situations** are the units of evidence. A constant YES already gets 72 decisions right. Report correct parts and performance on the 24 cases where neither part holds.

## Six fresh chats per decision

- Direct. Ask the combined question in the listed order and again with the two clauses exchanged.
- Joint. Request both judgments in one reply. Run it again with the claims exchanged. Put the answers back in the original order before scoring.
- Separate. Ask each condition in a fresh chat with only that claim. Use the same prompts as in the two-call tool.

Each direct or separate reply must be a single uppercase YES or NO. Each joint reply must have exactly two such words in order. Allow surrounding whitespace and whitespace between words. Do not recover partial answers from a malformed pair. Cutoffs, errors and invalid answers receive no credit. For joint and separate, require two valid judgments and apply inclusive OR in code. Keep both judgments even when the final answer is right.

## Decisions fixed in advance

Count the 96 correct final results possible per method. Count sets of four records with all final results correct, separately by wording. For joint and separate, count the 192 individual judgments, 96 exact pairs and correct results hiding an incorrect part. Count order changes only between valid replies. Report invalid decisions separately. Compare individual gains and losses with separate as the reference. Include both wording breakdowns and the cases where the same record changes result across wordings.

**Transfer.** On each 4B machine, separate must recover at least one correct result against each direct order and lose none. Require exact replay.

**One call.** On each 4B machine, each joint order must cost fewer tokens than separate, lose no previously correct final answer or individual judgment and introduce no invalid decision. Require exact replay. A cheaper final answer that loses a correct part fails. Each decision requires both 4B machines to pass. Leave the two-call default in place.

## Reproduction

Use greedy bfloat16 with six CPU threads, 24 rows and a 12-token cap. Each decision contributes six unique prompts. Repeat all 576 with mixed neighbors. Keep length, token inventory, batch row and mask fixed inside each block. Blocks cover eight direct passes, eight joint passes, four left and four right. For repeat pass j within a block, row i uses pass (i + j) modulo block size, counting from zero. Score first replies and compare every generated token through the stop.

Charge every first-pass request for the method, including failures, template and generated tokens through the first stop. Do not charge padding, replays or checks. Report calls and tokens separately. Actual speed and energy require separate measurements.

As a secondary check, run the command on both 4B machines one question at a time for situations 1, 6 and 10, both wordings and all four records. Check the two-call method and both joint orders. Report every difference from batch. Keep these results outside the decisions above.
