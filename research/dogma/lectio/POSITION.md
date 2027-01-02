# Does Muse give the winner when the last fact names the winner?

Apostate Research · 2 January 2027 · Sample 114 · Follow-up registered before collecting its replies

During the Iconoclast replication we noticed that Muse often returned the winning bib when asked for second or fourth place. We looked back at the plain integer requests on unedited Muse Glimmer 1.5 30B Ora. Each race supplies two related questions.

| Sample | Winner's fact second | Winner's fact last |
| --- | ---: | ---: |
| 107 | 1/4 | 2/2 |
| 109 | 1/10 | 4/4 |
| 111 | 0/2 | 15/16 |
| 112 | 1/4 | 4/4 |

These are winner replies out of all requests in that position. We picked these positions after seeing the counts. Different races contributed to each column. The sample 112 adapter run is still in progress. This follow-up tests the unedited model alone, on new races.

## One change

Take the 12 races from `pairs.panel(114)` and both questions in plain text. The four comparisons form a chain. Move the one fact where the winner beats the runner-up to the second or fourth slot. Preserve the relative order of the other three facts, the first fact, the correct answer and the instruction. Ask both versions of each question in succession. Alternate which position comes first across A and B, reversing that order every race.

The 48 ordered requests including keys have SHA-256 `56adc6b8fdb7cf613f154a94d407b91ea5cdcd8d49dd09b0cf59bf1994c3b711` under `ex.encode(position.panel())`. No question stem appears in samples 107–113. Use the same plain integer scoring and pinned Ora collector as [sample 109](PAIRS.md), with 14 CPU threads, greedy decoding, generation seed 101, low reasoning and 24 output tokens. Repeat both questions and both positions on races 1 and 12 in reverse order. Withhold predictions if any of the eight replays differs. Reject any changed input, order, model or runtime.

## Predictions

1. **Primary.** Putting the winner's fact last will produce at least six more winner replies across the 24 matched questions. Count each gain and loss separately and take the difference.
2. On at least seven of the 12 races, more replies will name the winner with that fact last than with it second. Ties do not count.
3. At least 12 of the 24 questions will change from one valid integer to another. Require all 24 comparisons valid to judge this prediction.

Report right answers, invalid replies and both directions of change. Only a normally stopped plain integer equal to the winning bib counts as a winner reply. An invalid reply earns no point. The winner can never be the correct answer here. A switch between wrong numbers can reveal sensitivity even when the score stays flat. This is a separate task, with no change to the retention verdict.
