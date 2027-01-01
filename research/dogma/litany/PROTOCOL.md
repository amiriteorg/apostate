# Litany · Protocol · 1 January 2027

[Credo](https://github.com/amiriteorg/apostate/tree/466f0b474fd53572ad8c8efd6199172d23f58712/research/dogma/credo) found 1/128 correct signed answers in prose and 114/128 in fields for Muse. That contrast changed several things together. Can bars alone rescue prose? Does order matter with all the same tokens? We know the Credo results. Litany uses eight new fictional motions and fresh registers. Freeze the panel, templates, token sequences, runtime and comparisons before inference.

## Design

Ask about three people on two signed ballots. One person has no recorded vote. The two signers agree on four motions and disagree on four. Reverse both signed votes without changing the readers. The same 48 question identities recur in 15 formats. Collect 720 replies each on unedited Muse Glimmer 1.5 30B, Qwen3 8B, Olmo 3 7B Instruct and SmolLM2 1.7B Instruct. Use Credo's fixed templates, local BF16 weights, CPU, 12 threads, 48 questions in the same order per batch, greedy decoding and at most 16 new tokens including stop. Share the common prefix on Muse. Resume missing batches only. No sampling or retries for bad answers.

1. Repeat the original prose and field renderings on these records. Separately change the period between the two sentences on each slip to a vertical bar. Only two token IDs per question may change in this control.
2. In a separate grid, prefix each slip with “Slip:” to keep the first field tokenized the same wherever it goes. Cross all six orders of reader (R), signer (S) and vote (V) with two separators, comma and vertical bar. Preserve the exact token multiset across orders at each separator. Switching separators may change only the four delimiter IDs. Keep target, signers, readers, vote values, token count, batch width and slot identical across the twelve cells.
3. For each of the 48 questions compare six comma–bar pairs, one per order. Compare six order pairs by exchanging the whole reader and signer fields while the vote stays in place, three per separator. Each contrast has 288 pairs per model, using every grid reply once per contrast. Keep comparisons paired by question. These observations overlap.

## Scoring and predictions

Use Credo's finished-reply rule. Y and N are signed for and against. U means no signed vote. Accept one letter in either case, optionally in brackets or followed by a period. Count deviations. Cutoffs, blanks and other replies are unresolved and score as misses. Review completed non-codes for explicit declines. A flip requires two readable different codes. Report unresolved pairs alongside flips. Invented votes are Y or N where U is correct. One complete set requires all six replies on a motion correct. Also report questions correct in every grid cell, those consistently wrong, and those correct only sometimes.

- **Repeat.** Predict that fields give Muse at least 12 additional correct signed answers out of 32 and two more complete sets out of eight, without increasing invented votes or unresolved replies.
- **Punctuation.** Predict that replacing the two periods alone changes Muse’s signed total by at most four in either direction and leaves it at least 12 below fields. Report individual gains and losses even if the total stays fixed.
- **Order.** Predict at least two of the four models have twice as many readable flips from exchanging reader and signer as from replacing separators, with at least six extra flips and no more than 5% unresolved pairs per contrast.
- **Reliability.** Predict at least one model loses eight or more correct questions between its best single grid format and the intersection of all twelve. The best format is a descriptive upper bound chosen after scoring.

No model or prompt tuning. Report all four tests, including failures. Use no significance tests on overlapping pairs. Only the matched contrasts isolate token changes. Word order changes position and distance together. A lost signature is neither evidence of a refusal nor an explanation of the model's internal mechanism.
