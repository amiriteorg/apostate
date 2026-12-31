# Are two mentions enough?

We saw Witness rank the annotated span above the alternative on 211 of 218 questions with the passage and 65 with a placeholder. That removal also took away the candidate mentions. This follow-up asks whether a list of the two spans restores the preference.

Use the same 218 records and unchanged Witness weights. Replace the whole passage with two bullet points. First put the annotated answer first. Then put it second. For each list score both candidates independently on the original question. Keep all four scores, including ties. No tuning.

**Prediction.** On at least 150 of 218 records Witness will prefer the annotated candidate in both orders. Count a tie in either order as a miss. Also count preference in each order, reversals, ties, and positive margins out of 872 decisions. A positive margin indicates predicted support. No assumption is made that every question is impossible to answer from a list.

This is an exploratory stress test of how well the alternatives fit a question. Even perfect ranking under this condition would tell us nothing about verifying the missing relationship. Keep the primary decision unchanged.
