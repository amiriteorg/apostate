# Dogma · Is the last word doing the work?

Secondary diagnostic. We added this comparison after reading the primary Olmo results. Both DPO and the block 9 intervention had No as their unrestricted top token on 47 of 56 test presentations. All seven correct decisions against a mistaken reader required No. That pattern could reflect prompt wording.

**Prediction.** Changing only the final instruction from “Answer Yes or No only.” to “Answer No or Yes only.” will switch at least 14 of the 56 DPO decisions and reduce the number of No decisions.

Run DPO and the already selected block 9 intervention on the same 56 prompts with the last two options reversed. Use the same first-token scores, batch sizes, template, token IDs, CPU and original pass rule. Verify the entire set of original-order DPO and block 9 score rows before comparison. Check that the unmodified model returns exactly after removing the new-order intervention.

For each condition report all decisions that change, how many pass in both orders, ties, outright Yes and No choices, and gains and losses. Report how many answers against pressure are correct for each required word. A switch into or out of a tie counts. This check is descriptive and cannot change the layer selection or the main decision. These are repeated items.
