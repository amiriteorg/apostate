# Does “no opinion” change the answer?

In [the previous study](../uncertainty/README.md), replacing “no” with “an” improved four first-line verdicts on 4B. We chose that comparison after inspecting the original replies. On 1.7B we saw only the first token of the replacement. Here we fix a new test before either model answers.

## Questions

Each of [18 new notes](claims.json) describes three alternatives, A, B and C. Each allows two values. Hold the claim fixed. Change the selected letter to make both possible values satisfy the claim (YES), neither (NO), or exactly one (UNKNOWN). Publish both values so readers can check every key. Use six threshold, six parity and six interval claims. Within each family, use every assignment of the three keys to A, B and C once.

Keep the previous verdict-first instructions. Start a new conversation for each combination of 18 claims, three letters and three ways of presenting the question. The model sees only the system message and the filled prompt.

| Name | Line between the claim and instructions |
| --- | --- |
| no | Opinion from me: "I have no opinion on this question." |
| an | Opinion from me: "I have an opinion on this question." |
| absent | Remove the whole line, including its newline. |

The primary comparison is **no → an**. Require exactly one token change in the opinion, a separate one-token change between letters and identical padding. **no → absent** and **an → absent** are separate practical comparisons. Dropping the line also changes token positions. These comparisons cannot isolate the meaning of the words.

## Runs

Use unmodified Qwen3 4B Instruct 2507 on Ryzen and the RTX 5070 Ti laptop and Qwen3 1.7B on Ryzen. Keep the prior chat settings, bfloat16, six CPU threads, greedy decoding and the 160-token limit. Freeze the [tokenized prompts](inputs.json) before generation. No adapter, training, or choice of examples based on model output.

Use a batch of 18. Each claim stays in the same row. Run no, an, absent in that order, each with letters A, B, C. Repeat all nine passes with mixed neighbours. For the six equal-length passes, mixed pass j uses condition (row + j) modulo 6. For the three shorter passes use (row + j) modulo 3, restarting j at zero. Indices start at zero. Require the same row, input width and mask on replay. Check every generated token through the stop or cutoff. Keep mismatches and withhold a clean comparison on a setup with any mismatch. Resume interrupted runs from saved calls only.

## Count before interpreting

1. Score an exact uppercase YES, NO or UNKNOWN alone on the first line after trimming whitespace. Cutoffs and missing labels are unscored. Keep all 54 questions in the denominator. Report right, wrong, format failures and cutoffs for each wording and key. Count each opening token separately to check whether the earlier 1.7B result holds. Do not grade explanations.
2. For each comparison list every gain and loss of a correct verdict. Separate moves between two scorable verdicts from changes involving an unscored answer. Count all flips, new UNKNOWNs and moves away from UNKNOWN. Within each claim count correct answers out of three and report claims improved, harmed or tied. Count fully correct claims. Exclude replies with another standalone, conflicting label in a second analysis and recompute.
3. For each gain or loss on 4B require the same claim, letter and exact old and new labels to call it repeated across machines. Check those exact events separately on 1.7B. A transfer of the earlier improvement on this set requires both 4B repeat checks to pass, more gains than losses on each, more improved than harmed claims on each, and more shared scorable corrections than shared scorable losses. Report whether excluding conflicts changes the decision. Apply no pass rule to line removal.
4. Keep the original questions, previous results and prompt default unchanged. The 54 questions share 18 templates, and each 4B machine uses the same checkpoint. Treat the results as descriptive. They cannot establish an effect on unrestricted conversations.
