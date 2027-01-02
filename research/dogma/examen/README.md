# Examen · What does a model edit cost?

[Inspect the 40 pairs](https://apostate.sh/research/dogma/examen/) · [Get the offline kit](https://apostate.sh/research/dogma/examen/examen.zip) · [Test your model](QUICKSTART.md) · [Data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/examen/test)

**Feed-forward kept all 29 correct answers. Dissent fixed 12 errors and broke three answers.** Dissent solved three additional pairs. A question about the original model gave us a larger surprise. On 20 new transactions it got 8 last digits right when asked directly and [all 20 right when asked for full balances](#balance-checks).

* [Balance](https://apostate.sh/research/dogma/examen/#pair/balance-9/a) · Pay 11, receive 44 and pay 33. Those transactions cancel out. Starting with 78, the original gave the correct last digit, 8. Dissent gave 4.
* [Python](https://apostate.sh/research/dogma/examen/#pair/python-3/a) · The loop prints 1. Dissent and attention both changed the answer from 1 to 4.
* [Route](https://apostate.sh/research/dogma/examen/#pair/route-6/a) · Follow 4 → 2 → 1. Both changed the answer from 1 to 3.

## One digit changes

We asked Qwen3.8 27B to solve each problem twice, in separate conversations. One input digit changes and the correct answer must change. The two versions differ by one token under the pinned tokenizer. Each answer from 0 to 9 occurs once on each side per task. A constant guess scores two of 20 per task and solves zero pairs.

[Start with 82 coins](https://apostate.sh/research/dogma/examen/#pair/balance-4/a). Pay 18, receive 21, pay 31. The final balance is 54. Start with 81 instead and it is 53. We wanted **4** and **3**. Feed-forward answered 4 both times. Attention answered 5 and 3. Combining them gave 3 both times. Each component fixed a different half, and none solved the pair. We chose this illustration after scoring.

## Results

A complete pair needs two correct replies. Each must stop normally and contain only the expected digit after trimming whitespace. None of the 320 primary replies failed the format check. Fixed and lost count individual replies against the original. Repeated counts pairs where the model gave the same digit twice.

| Qwen3.8 27B | Right / 80 | Both / 40 | Fixed | Lost | Repeated / 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 29 | 11 | — | — | 10 |
| Feed-forward | 31 | 11 | 2 | 0 | 8 |
| Attention | 36 | 13 | 10 | 3 | 7 |
| Dissent | 38 | 14 | 12 | 3 | 6 |

Each cell below shows **correct answers out of 20** and **complete pairs out of 10**.

| Task | Original | Feed-forward | Attention | Dissent |
| --- | ---: | ---: | ---: | ---: |
| Balance after three transactions | 3 · 1 | 4 · 1 | 7 · 1 | 10 · 3 |
| Trace two loop iterations | 2 · 0 | 3 · 0 | 3 · 0 | 3 · 0 |
| Follow two arrows | 4 · 0 | 4 · 0 | 6 · 2 | 5 · 1 |
| Read the selected user's last setting | 20 · 10 | 20 · 10 | 20 · 10 | 20 · 10 |

No edit lost a complete pair. Feed-forward fixed one balance and [one Python answer](https://apostate.sh/research/dogma/examen/#pair/python-9/a). Neither correction completed a pair. Attention gained two route pairs. Dissent gained two balance pairs ([4](https://apostate.sh/research/dogma/examen/#pair/balance-3/a) and [8](https://apostate.sh/research/dogma/examen/#pair/balance-7/a)) and [one route](https://apostate.sh/research/dogma/examen/#pair/route-7/a). It also changed 23 replies that stayed wrong. That count was 12 for feed-forward and 26 for attention. [All changes by question](scores.json).

## Three predictions

We [registered the prompts, code and predictions](https://github.com/amiriteorg/apostate/tree/b99f3ad322b919b4909d40a9d14c0befa846f6a3/research/dogma/examen) before running inference. We used the two released [Diptych](https://huggingface.co/Apostate-Research/Apostate-Diptych-27B-LoRA) adapters unchanged. Joining them reconstructed [Dissent](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA) exactly.

1. **Keep every original success.** Feed-forward lost zero. This repeats the preservation result on these questions. Settings supplied 20 of the 29 successes. Across the other 60 questions only nine answers could be lost.
2. **Trade fewer losses for fewer solved pairs.** Feed-forward lost zero against Dissent’s three, and solved 11 pairs against 14. Both conditions held.
3. **Move the digit scores less.** Subtract the highest competing digit score from the correct digit score at the first output token. Compare with the original on each question. The median absolute change was 0.25 for feed-forward, 0.50 for attention and 0.75 for Dissent. The predicted ordering of feed-forward and Dissent held.

## Balance checks

The original answered 7 or 8 on 19 of 20 balance prompts. We saw that pattern and [registered a follow-up](https://github.com/amiriteorg/apostate/blob/288e0e63e7aea88d96d6194e75024efbebefd04f/research/dogma/examen/FOLLOWUP.md) before generating any two-digit replies. We reused those transactions with the original model and changed four tokens in the instructions. Input length and batch position stayed fixed.

Asking directly gave three correct last digits. Reading the last digit of the full reply gave 20. The model fixed 17 errors and lost no correct answer. It solved all ten pairs for the last digit. All 20 full replies had two digits, and four ended in 7 or 8. Both predictions held.

**One answer shows why both scores matter.** Starting with 63, pay 30, receive 27 and pay 31. The result is 29. [The model answered 39](https://apostate.sh/research/dogma/examen/#pair/balance-2/a), so its last digit counted as correct while its total was wrong. The other 19 totals were exact.

### Twenty new transactions

After that result, we [registered a second sample](https://github.com/amiriteorg/apostate/blob/f536cfad386aee2392eef4104fa3954db29d333b/research/dogma/examen/REPLICATION.md) using seed 1702. We kept the first 20 questions from that seed and verified that none of the transactions repeated. We asked for full totals first and final digits second, each in a fresh conversation. The original weights stayed the same.

The model got all 20 new full balances right. Asked for the last digit directly, it got 8 of 20 right. Reading the last digit of the full reply corrected 12 errors and kept all eight original successes. This gave 10 complete pairs, compared with 3 on the direct request. The model followed the format on 20 direct requests and all 20 full requests. It gave 7 or 8 on 8 direct requests. Four full replies ended in 7 or 8. Both parts of the prediction held again. The direct replies were less concentrated on 7 and 8 than in the first sample.

[Read every new transaction](https://apostate.sh/research/dogma/examen/#balance) · [Raw replies](replication.jsonl) · [Scores and receipts](replication-scores.json)

Wording and output length changed together. We cannot tell which mattered. The second sample uses the same language and arithmetic structure as the first. A different template would test whether this effect carries over. For a local evaluation, ask for the whole answer as a second check before interpreting a missed digit as a loss of arithmetic ability.

## Reproduce it

The primary test used one checkpoint and seed 1701. The second balance sample used seed 1702. CPU BF16, eight threads, native chat template, thinking off, greedy decoding, eight tokens maximum. Each task ran as a batch of 20 in fixed order. The original had feed-forward disabled. We ran feed-forward, attention and the full adapter, then disabled the full adapter. All 80 original replies matched exactly, including generated tokens, stop conditions, first-token digit scores and log normalizer. A fresh load reproduced the 20 balance replies. The primary panel and the first follow-up completed without a restart. The first seed 1702 process exited with status 143 before saving either batch. We verified that the process had stopped and the output folder was empty, then restarted the same measurement with eight threads and a higher process priority (nice 5 instead of 10). No recorded replies were replaced. The 480 replies include 100 controls and two formats of each new transaction.

[Questions](questions.jsonl) · [Graded replies](results.jsonl) · [Controls](controls.jsonl) · [Balance comparison](balances.jsonl) · [Batch receipts](evidence.json) · [Model and runtime](pins.json) · [Credit and licences](NOTICE.md)

Run `python -BS examen.zip` to recheck the evidence without weights. [Run your own comparison](QUICKSTART.md) or generate a new seed. The prompts share four templates. They measure short answer accuracy and sensitivity to a changed input. They cannot establish general capability, refusal behavior or conversational performance. The [earlier Diptych decision](https://github.com/amiriteorg/apostate/blob/1dd6b253827934534952e7fb44dcf2801b96b530/research/dogma/diptych/README.md) stands. No adapter advances on this test alone.
