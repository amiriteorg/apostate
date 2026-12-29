# When should we ask again?

We designed this rule after inspecting the [first set](../PROTOCOL.md). The direct pair got 21 of 54 right on each 4B machine. Combining only the singles gave 12 correct answers and 42 abstentions. Keeping the original answer when we could not combine the singles gave 30 correct answers. On 1.7B the latter approach changed three UNKNOWN answers to wrong definite answers in the original order. Test that risk on fresh examples before recommending anything.

## Fixed rule

1. Ask about the pair. Keep the original result unless it is exactly UNKNOWN.
2. Ask about the first number alone in a fresh chat. If the verdict is neither YES nor NO, keep UNKNOWN and stop.
3. Ask about the second number alone. Use the single verdict only if both replies agree on YES or both agree on NO. Otherwise keep UNKNOWN.

Use the [frozen implementation](../../../parts_report.py) in both orders. For the reverse prompt, ask about the second listed value first. No answer key, confidence score or earlier message is available to the decision function.

## Test

Use [18 new claims](claims.json) with new subjects and numbers assigned before generation. They share the original three families and prompt template. The same 54 pairs get the same five views as in the [original protocol](../PROTOCOL.md). Keep its model settings, one-word scoring, repeat requirements, input checks and diagnostics. Keep these records separate. The code lookup is a control and never part of the rule.

Replay the rule on independent saved replies. Count calls and unpadded input tokens for the questions the rule would request, excluding repeats. These are estimates for this batch layout. A live sequence of separate calls might produce different tokens. Measure direct and reversed orders separately. Report each correction, each lost correct answer and **every change to a wrong definite verdict**, including wrong UNKNOWN to wrong YES or NO. Count claims improved, harmed or tied by the number right out of three.

To pass on 4B, require clean repeats, more claims improved than harmed and zero changes to wrong definite answers on both machines in both orders. Require at least one identical pair fixed in both orders on both machines. For 1.7B apply those conditions on its single machine. Report both outcomes even if they differ. Keep the rule experimental regardless of the result. These are related arithmetic examples, with no evidence about general conversations or unseen prompt families.
