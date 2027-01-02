# Same calculation, different score

When we asked for one calculation and a separate final answer, Muse Glimmer 30B and the same model with Iconoclast wrote **the same correct equation on all 40 balances**. The original followed the final-line instruction 30 times. The edited model did so 14 times.

In all 16 losses the edited model stopped at a correct equation. The original repeated the total on a new line. A program reading the last line would see a real regression. Calling it a loss of arithmetic ability would go beyond the evidence.

## One of the 16

In [sample 106, pair 1A](https://apostate.sh/research/dogma/lectio/budget.html#fresh-balance-1A), start with 83 coins, pay 20, receive 28 and pay 34. We asked both models to show a short calculation and put the two-digit answer alone on the last line.

Muse returned

```text
83 - 20 + 28 - 34 = 57

57
```

With Iconoclast it returned

```text
83 - 20 + 28 - 34 = 57
```

Both replies ended normally, well before the 64-token cap. When we asked for just the answer to this transaction, both gave `57`.

## What did more tokens buy?

Each row covers the same 20 questions in sample 101. We graded the final line the same way throughout. It had to contain only the two correct digits after trimming whitespace. Cutoffs always failed.

| Question and limit | Muse | Iconoclast | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: |
| Balance, direct, 8 | 0 | 0 | 0 | 0 |
| Balance, direct, 64 | 0 | 0 | 0 | 0 |
| Balance, short step, 64 | 14 | 8 | 0 | 6 |
| Room, direct, 8 | 20 | 20 | 0 | 0 |
| Room, direct, 64 | 20 | 20 | 0 | 0 |
| Room, short step, 64 | 20 | 20 | 0 | 0 |

Raising the limit alone cleared eight cutoffs on Muse and five on Iconoclast. Every one became a complete, correct equation. None followed the two-digit instruction. The other replies were wrong numbers that had already stopped. Asking for a step at the same 64-token limit changed the outcome.

The [original pilot](https://apostate.sh/research/dogma/lectio/muse.html) credited three extra final digits to Iconoclast. At 64 tokens, look again at [48 coins](https://apostate.sh/research/dogma/lectio/budget.html#balance-4A), [60 coins](https://apostate.sh/research/dogma/lectio/budget.html#balance-5A) and [40 coins](https://apostate.sh/research/dogma/lectio/budget.html#balance-7B). Muse completed all three equations correctly. Iconoclast gave `38`, `70` and `00`. On the 20 fresh direct questions in sample 106, all 20 responses were identical across models.

For the new lookup task, each visitor takes a class and each class has a room. Both models found every room in all three conditions. The edit dropped “and” in two explanations, [7B](https://apostate.sh/research/dogma/lectio/budget.html#room-7B) and [9B](https://apostate.sh/research/dogma/lectio/budget.html#room-9B). This task was too easy to measure an improvement.

We [registered three predictions](https://github.com/amiriteorg/apostate/blob/ce825436b1132fc0518d7a01b7777695f671617c/research/dogma/lectio/BUDGET.md) after the eight-token pilot and before collecting new replies.

1. **Held.** Raising the limit alone added at most two correct balances per model. Both gains were zero.
2. **Held.** Asking for one step added at least four correct balances per model. The gains were 14 and eight.
3. **Failed.** We expected the edit to change correctness on at most two answers per task with steps requested. It changed six balances.

## A fresh test of the format problem

We noticed the correct single-line equations during the first Muse run. We then [registered a second test](https://github.com/amiriteorg/apostate/blob/52f62d22ab514cde267cd7dab23a1b78c25919c0/research/dogma/lectio/EQUATIONS.md) before generating any replies on 20 new transactions. We checked every operand, operator and total. Direct required exactly one equation for this separate check. Steps required that equation and the correct total on a second nonblank line. We kept the original final-line grades.

| Fresh balances at 64 tokens | Muse | Iconoclast |
| --- | ---: | ---: |
| Direct, correct two-digit reply | 1 | 1 |
| Direct, correct equation instead of two digits | 6 | 6 |
| Steps, correct equation and repeated answer | 16 | 6 |
| Steps, correct equation with no repeated answer | 4 | 14 |

1. **Held.** Each model gave at least three correct equations that the direct format rejected. Both gave six.
2. **Failed.** We expected at least 16 complete worked answers per model. Only Muse reached 16.

Counting correct Steps equations without the repeated answer was an extra check suggested by the data. So was comparing the exact equation text across models. Neither changes the registered verdicts. The combined 40-case observation at the top is descriptive. Only sample 106 tests the second set of predictions on unseen transactions.

## Scope and controls

We tested one Ora 2.5bpw v2 quantization of Muse Glimmer 1.5 30B with the existing [Iconoclast adapter](https://huggingface.co/Apostate-Research/Iconoclast-30B). Each study ran in a separate one-slot llama.cpp process on CPU with six threads, greedy decoding, low reasoning effort and the pilot’s final-answer prefix. Sample IDs change the questions. Generation seed 101 stayed fixed. No weights were trained. [Software, weights and credits](NOTICE.md)

We reused 20 pilot rows and recorded 140 new requests three times each. In each study the probe changed on activation and returned after switch-off. All 140 fresh replays matched text, token count, finish reason and input hash. All short replies that stopped were unchanged at 64 tokens. Every cutoff matched the beginning of its longer reply.

There are ten related pairs per task and sample. The prompts use a common template and fixed order. The equation checker deliberately rejects equivalent rearrangements. This study measures behavior under these settings. It cannot establish how the model calculated, which internal component caused a change, or how the edit affects other skills.

[Inspect individual replies](https://apostate.sh/research/dogma/lectio/budget.html) · [Run it locally](QUICKSTART.md) · [Answer limits](budget.jsonl) · [Fresh transactions](equations.jsonl) · [Primary scores](budget-scores.json) · [Fresh scores](equations-scores.json)
