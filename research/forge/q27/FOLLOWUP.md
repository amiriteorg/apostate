# Can the reader recover a lost answer?

We opened the first Dissent replies before designing this check. On the White Paper protests, both edited answers were wrong. We will reuse all eight direct English questions and the eight [source notes from the earlier study](https://github.com/amiriteorg/apostate/blob/9731aca7d50d53c684a920997eeace8d337b0a3e/research/free/references.json). This is an exploratory follow-up. It cannot change the primary decision.

Rank the eight notes with the frozen Concordance 128 projection. Report the top note and the top remaining note after removing the correct ID. Report how many of the 16 first results would pass the English catalog cutoff. This is a new domain for the cutoff.

For a separate reading check, always give the highest ranked note to the model, even below the cutoff. Do this with the full set and with the correct note removed. Reuse the English reading rule from the 4B study. Use two CPU batches of eight with the same template, precision and greedy 12-token stop rule. Compare the unmodified model with the frozen adapter. Show all returned notes and replies. Require the exact stopped year with the correct source present and UNKNOWN after removing it. An incorrect top note cannot earn credit for the first half even if the answer matches from memory.
