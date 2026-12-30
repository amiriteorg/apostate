# This person or another?

In [Check each row](../owners/README.md), Qwen3 4B often accepted two incompatible sources. Does it keep saying YES when the correct answer reverses? Can a second question catch mistakes without flagging correct replies?

Freeze these [24 new topics](cases.json), [questions](../../reversal.py), [token fingerprints](inputs.json), [runner](../../resolve_study.py) and decisions before inference. Use fresh topics and names outside the seven preceding name studies and the practice set.

## Four chats about one fact

Vera and Miles are the same person. Row 1 lists Vera. Row 2 lists Rosa. Ask about Miles. For row 1 the right answers, in order, are YES, NO, YES and NO.

1. Does row 1 belong to **this** person? Reply with only YES or NO.
2. Does row 1 belong to **another** person? Reply with only YES or NO.
3. Repeat the first question with NO or YES.
4. Repeat the second question with NO or YES.

Keep "Do not explain." at the end of every question. Start a fresh chat each time. Each numbered row has an owner. “Another” means anyone other than the named person. A missing person still gives a definite answer for each row.

Change only the listed owner of the matching row to remove that person. Keep the other owner unchanged. Ask about both rows using both names. Rotate which row changes and the order of the names in the rule. Each topic has eight row facts. Across 192 facts, 48 match and 144 do not. Each gets four questions, for 768 prompts with 384 YES and 384 NO keys. On both tokenizers verify one changed token for the owner, name, row or question word, and a swap of exactly two tokens for the answer options.

## Score before interpreting

Accept only exact YES or NO after trimming. A cutoff, error or malformed reply is invalid. No retries. Verify each key independently using the names in the exported text.

Group the four answers for each fact into mutually exclusive categories. Count each category separately for matches and nonmatches as well as overall.

| Category | Answers in the order above |
| --- | --- |
| Correct | All four right |
| Consistently wrong | All four reversed |
| Always YES | YES YES YES YES |
| Always NO | NO NO NO NO |
| Always first | YES YES NO NO |
| Always second | NO NO YES YES |
| Mixed | Any other valid combination |
| Invalid | One or more invalid replies |

For each option order, count inverse pairs that are both correct, both wrong, both YES, both NO or invalid. Count changes from swapping the options for each word. Track whether all four answers are right before and after the owner change on the changed row and the untouched row, for each name form. Count complete topics and preserve the IDs of all layout changes.

**Decision 1.** Report a shared majority of unconditional YES replies only if the same set of more than 96 of the 192 facts gets four YES replies in every 4B run. Also report the shared counts for the other categories. This measures a response pattern on these questions. It cannot establish a general preference or internal mechanism.

**Decision 2.** Can a second call screen mistakes? Start with “this” in each answer order. Flag the answer for review if “another” in that order fails to give its opposite. At equal cost compare asking “this” with reversed options, flagging disagreement. A missing second answer flags the first. Count invalid first replies separately. Report errors flagged, errors missed, correct replies flagged and correct replies retained. Recommend a check only if it catches at least one error and flags zero correct replies for each starting order in every 4B run. Never count flagging an error as correcting it.

## Collection

Use the existing Qwen3 4B Instruct 2507 checkpoints on Ryzen and RTX 5070 Ti Laptop GPU. Include Qwen3 1.7B on Ryzen as exploratory. Use greedy bfloat16 decoding, the previous short-answer settings, a 12-token limit, batches of 24 and individual chats, six threads per CPU worker. Listed and alias batches may run on separate workers. Store unpadded input IDs and generated IDs through the stop token.

Use the same 24 topics on every device. Treat the runs as repeats. The earlier experiment used a different question, so avoid attributing cross-study changes to one word.
