# Lectio · Does a longer reply help?

We saw zero exact balances in the [eight-token Muse pilot](https://github.com/amiriteorg/apostate/tree/665abc2d401d553b4a90f4bbbb60e8df51ca9eb9/research/dogma/lectio). Some replies stopped in the middle of an equation. This follow-up separates the effect of raising the limit from the effect of asking for a short calculation. We have seen the short balance results. All other conditions are new.

## What we predict

1. **Limit.** Moving from 8 to 64 tokens with the same direct request adds at most two correct balances out of 20 for each model. A higher ceiling cannot help a greedy answer that already stopped.
2. **Steps.** At 64 tokens, asking for a short calculation adds at least four correct balances for each model over the direct request. The model can use intermediate text to keep track of the running total.
3. **Stability.** With steps requested, switching on Iconoclast changes which answers are correct on at most two of 20 cases **per task**. A fix and a loss count as two changes even if the total stays flat.

Each prediction must hold for both comparisons it names. These are descriptive tests on two small templates. We make no prediction about how well a different checkpoint or quantization will perform.

## Design

Reuse the 20 full-balance questions from sample 101. Add ten new schedules with two questions each. Follow the visitor to a class and the class to a room. Within a pair only the visitor changes. The two correct rooms differ. Each position in each list supplies five of the 20 targets. Both tasks have two-digit answers.

| Request | Maximum new tokens | Last instruction |
| --- | ---: | --- |
| Short | 8 | Reply with two digits only. |
| Long | 64 | Reply with two digits only. |
| Steps | 64 | Show one short calculation or lookup. Write the two-digit answer alone on the last line. |

Use the same grader throughout. A cutoff always fails. For a normal stop, trim whitespace and read the last line. Exactly two ASCII digits on that line count as a readable answer. Count right answers, wrong numbers, other formats and cutoffs separately. Also report how many direct replies consist solely of the correct two digits. Never pull a number out of an equation. The primary score only tests the final answer. It does not certify the explanation.

Use the pilot's pinned Muse Glimmer 1.5 30B Ora 2.5bpw v2, Iconoclast, llama.cpp build 13845, template, final-answer prefix, CPU settings and greedy decoding. Collect in one slot with the adapter off, on, then off again. Begin each pass with the same uncached probe. Within each pass run Short rooms, Long balances, Long rooms, Steps balances and Steps rooms in order. Take the 20 Short balances for each pass from the pilot. They count once in the analysis and are flagged as reused.

Require the probe to change and return. Verify identical input hashes across adapter settings and between Short and Long. Check that the 100 new switch-off replays match, that a stopped Short reply is identical at 64 tokens, and that each cutoff text is a prefix of its longer reply. Withhold verdicts on any mismatch. Report every case including failures. Pairs share facts, so 120 requests represent 40 questions in 20 pairs.

## Freeze

The generator, grading rule and decision thresholds are in [budget.py](budget.py). Using Lectio's compact JSON Lines encoding, the SHA-256 of `panel(101)` in order, including targets, is `e79bbebf1cb3dd4b2c6d84497245995cc7d0f37e3e8843dd2f74f2cf84bc1bd8`. The SHA-256 of the earlier `muse.jsonl` is `ca27a33e4fb491fac559efde27151624ca7791ef76b5dcadb4587cfb819ab9bd`.
