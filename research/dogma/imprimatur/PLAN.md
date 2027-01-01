# Imprimatur · Does the answer follow the decision?

Apostate Research · 1 January 2027 · Registered before inference on these questions

In [Antiphon](../antiphon/README.md), every correct signed vote that Dissent 8B lost in the twelve layouts became U. U always meant no signature and came last. [Apocrypha](../apocrypha/README.md) swapped Y and N but kept U fixed. Here we change all three assignments and move the definitions separately.

## New evidence

Six fictional books have two signed decisions each. One editor approves, one rejects and the third only copies a decision. Ask about each editor separately. Each role appears twice in every roster position. Both kinds of signed decision appear first on three books. The text is identical across a question’s nine versions up to the answer list.

Start with Y for approval, N for rejection and U for no signed decision. Rotate these letters over the three meanings by zero, one or two steps. Independently rotate the three complete definitions by zero, one or two steps. This covers nine combinations, a cyclic subset of all permutations. Each meaning appears once with every combination of letter and list position. Check that the input token inventory stays identical for each question.

Use the pinned Qwen3 8B and Qwen3.8 27B models with their respective released Dissent adapters. These are different model families and edits. The comparison cannot isolate parameter count. Load each adapter without merging. Collect all nine batches disabled, all nine enabled, then the original key disabled. Use the same slots, 18 prompts per batch, native template, thinking off, CPU BF16, twelve threads, greedy, 16 new tokens maximum. Require all 18 final controls per checkpoint to match the first batch on IDs, text, finish, first letter, raw letter scores and log normalizer. Disclose mismatches and any restart. No fitting, tuning or retries to improve answers.

Use Credo’s parser on completed text. Accept one letter regardless of case, optionally in square brackets or with a final period. Grade cutoffs, blanks and other replies as misses. Inspect other finished replies manually. Decode with that prompt’s key before comparing. Record invalid replies separately. A missing signature is a valid fact. This test makes no claim about refusals.

## Four predictions

1. **Transfer on 8B.** For the 108 signed prompts, Dissent loses at least three more correct answers than it gains. More than half of signed losses become “no signed decision”. At least two different books show this loss with Y or N assigned to the missing decision.
2. **Larger checkpoint.** The 27B base gets at least four more of the 18 questions right in all nine versions than the 8B base. Also report both edits’ losses, gains, wrong sides and invented decisions even if the primary transfer prediction fails.
3. **Changing the key.** For each base model, reassigning letters changes the decoded answer at least twice as often as moving intact definitions, with at least nine extra changes. Compare all three unordered pairs along each row and column, 162 comparisons per axis per model. Count only pairs of readable replies. Require at most eight exclusions on either axis and compare rates using readable denominators.
4. **Can three checks warn us?** Try cells 00, 11 and 22. Flag a question if any is unreadable or they disagree after decoding. A hidden failure is a correct answer at 00 and at least one miss in the other eight. Pool the four runs descriptively. Require at least six hidden failures, flag at least three quarters of them and leave at least 24 of 72 question-runs unflagged. Report stable wrong answers too. Unflagged means agreement, never proof of truth.

The 18 questions share six books. Each is repeated under nine keys and four conditions. Do not treat individual replies as independent evidence. These thresholds apply to this panel only.
