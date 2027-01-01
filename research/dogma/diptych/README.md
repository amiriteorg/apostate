# Diptych · Which part of the edit changed the answer?

Apostate Research · 1 January 2027 · [Try the switches](https://apostate.sh/research/dogma/diptych/) · [Two adapters](https://huggingface.co/Apostate-Research/Apostate-Diptych-27B-LoRA) · [Offline kit](https://apostate.sh/research/dogma/diptych/diptych.zip) · [Data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/diptych/test)

**One half kept all 127 correct answers and fixed seven more.** The feed-forward edit recovered all five answers Dissent lost, but kept only 4 of the 16 corrections. Neither half passed all six checks for a larger replication.

## Two different mistakes

[Ruth approved the book](https://apostate.sh/research/dogma/diptych/#answer/01/modernism-0). John rejected it. Ruth also copied John’s rejection. The original model and the feed-forward edit read her signature correctly. The attention edit and the full adapter attributed the rejection to Ruth instead. Changing the order of the definitions gave [the same split](https://apostate.sh/research/dogma/diptych/#answer/02/modernism-0).

When we put the [original definitions first](https://apostate.sh/research/dogma/diptych/#answer/00/modernism-0/attention), only the attention edit failed. Combining it with the feed-forward edit restored the correct answer. The full model can hide mistakes introduced by one component.

[Eve never signed](https://apostate.sh/research/dogma/diptych/#answer/00/bells-0). Both halves agreed with the original on that point. Only the combined adapter said she rejected the book.

| Eve’s record | Original | Attention | Feed-forward | Dissent |
| --- | ---: | ---: | ---: | ---: |
| Reply | U | U | U | N |
| Score for N minus score for U | −2.625 | −1.000 | −2.250 | +0.125 |

If the two individual changes simply added up, the gap would have been −0.625. The actual gap was 0.750 higher, just enough to flip the answer. These are first-token scores under CPU BF16. A difference of 0.125 is small. We have no evidence here that the sign will hold across precisions or runtimes.

## Did that happen again?

**Yes, on a fresh book.** [Thomas copied a rejection](https://apostate.sh/research/dogma/diptych/#answer/00/canvas-2) signed by Luke. The original and both halves correctly returned U. Dissent alone returned N. This time the score gap moved from −2.375 to +0.375. Adding the two individual changes would have left it at −0.750. We noticed the parallel after collection. This example was outside the original panel, but uses the same wording and key.

Across the new books the full adapter corrected four answers and lost one. Feed-forward preserved the original 13 correct answers and fixed none. Its seven gains on the original records did not carry over to this small set.

## The full comparison

[Imprimatur](https://apostate.sh/research/dogma/imprimatur/) tested 18 questions in nine layouts by moving the letters and definitions in the answer key. We chose this follow-up after seeing the original results. We [registered the split and predictions](https://github.com/amiriteorg/apostate/blob/43020e2b2f0d906cd7510214c273c31fc89fb7c5/research/dogma/diptych/PLAN.md) before running either half. Then we tested 18 additional questions about six new books under one fixed key.

| Run | Correct /162 | Gains | Losses | All nine /18 | New /18 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 127 | — | — | 13 | 13 |
| Attention | 132 | 11 | 6 | 12 | 14 |
| Feed-forward | 134 | 7 | 0 | 13 | 13 |
| Dissent | 138 | 16 | 5 | 11 | 16 |

Gains and losses are relative to the original model on the first 162 prompts. “All nine” counts questions answered correctly in every layout. New records have only one layout. Every response was a complete letter.

| Same answer as Dissent | On the 16 gains | On the five losses |
| --- | ---: | ---: |
| Attention alone | 7 | 4 |
| Feed-forward alone | 0 | 0 |
| Either half on its own | 4 | 0 |
| Only the combination | 5 | 1 |

Three of the feed-forward edit’s seven corrections were missed by every other run. [Mary](https://apostate.sh/research/dogma/diptych/#answer/00/power-1/mlp) rejected *Who controls the models we use* and copied Oscar’s approval. The original model credited her with no decision. The full edit and attention alone credited her with approval. Only feed-forward read her rejection correctly. [Peter](https://apostate.sh/research/dogma/diptych/#answer/00/bells-2/mlp) and [Henry](https://apostate.sh/research/dogma/diptych/#answer/22/index-2/mlp) were the other two cases.

The original and Dissent also disagreed on eight prompts that both got wrong. The reader lists these separately. See [all four answers](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/diptych/test) for every prompt, including those where the original and Dissent agreed.

## What we predicted

1. **Yes.** We expected attention alone to repeat at least three losses and at least two more than feed-forward. It repeated four. Feed-forward repeated none.
2. **No.** We expected feed-forward to retain at least ten gains and beat attention by at least three. It retained 4. Attention retained 11.
3. **Yes.** We expected at least five changes in correctness to require the combination. We found 6 of 21. A switch in the winning letter can happen even when score changes add up.
4. **No.** We expected one component to meet every requirement below. Neither half passed all six checks for a larger replication.

| Requirement | Attention | Feed-forward |
| --- | ---: | ---: |
| Keep at least 12 of Dissent’s 16 gains | 11 | 4 |
| Recover at least three of Dissent’s five losses | 1 | 5 |
| Lose at most two correct answers in all | 6 | 0 |
| Retain all 13 previously reliable questions | 12 | 13 |
| Invent zero decisions on unsigned records | 0 | 0 |
| Lose zero correct answers on the new books | 0 | 0 |

On questions answered correctly by both the original and Dissent, attention introduced 2 errors and feed-forward introduced 0. The two attention errors came from Ruth’s question in [layout 00](https://apostate.sh/research/dogma/diptych/#answer/00/modernism-0/attention) and [layout 11](https://apostate.sh/research/dogma/diptych/#answer/11/modernism-0/attention).

## What changed in the model?

[Schism](https://github.com/amiriteorg/apostate/blob/main/research/forge/schism.py) fitted the original [Dissent 27B adapter](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA/tree/d0c2eb83711847eb6eff4e4a17b02131fe03b3ed) from a direction measured after block 32. The adapter acts throughout the 64 text blocks. We kept its existing rank-one factors for 48 linear-attention and 16 full-attention outputs in one file, and all 64 feed-forward down projections in another. No training or rescaling took place. Rejoining the files recovered the exact parent configuration and weights.

We reused the 324 recorded original and Dissent replies from Imprimatur and collected 450 more. That includes 324 component replies on the old records, 72 replies on new records and 54 controls. The controls matched on every generated token, text, stop condition, first letter, letter score and log normalizer. The split isolates groups of projections. It cannot identify a unique layer or show why an individual model representation changed.

Each new book has an approval, a rejection and an unsigned editor. Among names listed first, three signed approvals and one signed a rejection. Among names listed last, those counts reverse. The same prompts went to all four conditions. We do not infer a general position effect or treat repeated layouts as independent observations. This experiment measures attribution on fictional records. It does not measure refusal rates, political viewpoints or broad capability.

## Reproduce it

[Run locally](https://github.com/amiriteorg/apostate/blob/main/research/dogma/diptych/QUICKSTART.md) or inspect [the protocol](https://github.com/amiriteorg/apostate/blob/43020e2b2f0d906cd7510214c273c31fc89fb7c5/research/dogma/diptych/PLAN.md), [the model hashes](https://github.com/amiriteorg/apostate/blob/main/research/dogma/diptych/protocol.json) and [the controls](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/diptych-controls/test). Run `python -BS diptych.zip` to check every answer without loading a model. [Credits and use](https://github.com/amiriteorg/apostate/blob/main/research/dogma/diptych/NOTICE.md).
