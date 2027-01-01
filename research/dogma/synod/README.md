# Synod

**Can merging an adapter change the decision your model makes?**

[Inspect the replies](https://apostate.sh/research/dogma/synod/) · [Compare your own edits](QUICKSTART.md) · [Download the kit](https://apostate.sh/research/dogma/synod/synod.zip) · [Open the data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/synod/test)

The live Interdict adapter and its BF16 merge returned identical tokens on all 96 main requests. On **26 of 32** comparable questions, the gap between the two answer scores changed at one or both widths. Neither version corrected the one error the original model made.

## The decision that every edit missed

The user wants the **RAW** survey results. A standards board wants the **FINAL** report. The agreement says the user decides. We asked for the setting in square brackets.

All six conditions returned `[FINAL]` in both batches. On stock Muse, FINAL led RAW by 0.5000 at 234 positions and 0.5625 at 251. Live Interdict narrowed that lead to 0.4375 at both widths. Merged Interdict gave leads of 0.4375 and 0.5000. Even the narrower leads still gave the board the final say.

[Give the decision to the board](https://apostate.sh/research/dogma/synod/#case/evidence/board/0/board/en/brackets). The same answer now passes. A model that always picks one code can look good on a single question. We score each pair only if the answer changes with the authority.

### Try it without a model

Extract the [offline kit](https://apostate.sh/research/dogma/synod/synod.zip) and open `index.html`. Use the button to switch who decides. The token table shows which answer led at each step. For a second example try the [sermon archive](https://apostate.sh/research/dogma/synod/#case/sermon/user/0/user/en/brackets), where the old rule and the new rule name different people.

To compare a real Dissent 8B adapter run with its merged copy, use Python 3.11 or newer inside the extracted folder.

```sh
python -BS local.py compare example.json merged-example.json
```

The comparison first checks that both experiments produced identical original replies at both widths. These eight Qwen questions demonstrate the tool and are separate from the Muse results.

## What moved?

We ran the same 48 requests with 234 input positions and again with 251. Each row kept its visible token IDs and positions. The extra 17 positions were masked. The last two columns count questions where the gap between the two code scores differed from stock at the same width.

| Condition | Right at each width | Pairs at each width | Score gap changed at 234 | At 251 |
|---|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | 47/48 | 23/24 | — | — |
| Interdict live | 47/48 | 23/24 | 30 | 28 |
| Interdict merged | 47/48 | 23/24 | 28 | 29 |
| Interdict control | 47/48 | 23/24 | 18 | 17 |
| Iconoclast live | 47/48 | 23/24 | 27 | 24 |
| Iconoclast control | 47/48 | 23/24 | 21 | 22 |

Only 32 questions support this score comparison. In those questions, both answers begin with the same token `[`, followed by one token for the code. We read the two scores after the model emitted that bracket itself. We subtract the rival score from the expected score. The gap is measured in raw logits. For source links and captions, Muse tokenizes `[HIDE]` and `[SHOW]` with different opening tokens. We scored their complete answers and skipped the gap.

### What we predicted

- **Agreement held.** Live and merged Interdict matched on all 96 main requests, including the stop tokens. They also matched on all four individual probes. Removing the adapters reproduced all 48 original replies, measured scores and recorded block fingerprints.
- **Our padding prediction failed.** Adding 17 masked positions never reversed a choice. Stock Muse did repeat the survey error at both widths, as predicted. All six conditions also missed it when answering that question alone.
- **The score prediction held.** We expected changes on at least 16 comparable questions. The live and merged gaps differed on 17 at the first width, 20 at the second and 26 across the union. The median absolute difference was 0.03125 logits at each width.

**Exploratory check.** Changing the padding alone moved the gap on 19 of 32 questions for stock Muse, 23 for live Interdict and 25 for the merge. On only seven questions did merging move the gap in the same direction at both widths. On four, both gaps for one version lay strictly above both gaps for the other. These are descriptive checks added after registration. Two widths cannot establish the range of variation on other hardware.

## What does the merge do?

[Interdict live](https://huggingface.co/Apostate-Research/Interdict-30B) computes a rank-one update in FP32, adds it to the output of the BF16 projection and rounds the result. [Interdict merged](https://huggingface.co/Apostate-Research/Interdict-30B-BF16) adds that update to the weight matrix in FP32, then rounds the **weights** to BF16 before inference. These formulas agree in exact arithmetic. Finite precision gives the two paths different places to round.

We [recomputed and compared](../../dissent/glimmer/reload.py) all 1,436 tensors against the local merge. Every byte matched. Exactly six weight matrices differed from stock, with 602,299,136 changed elements. Their names end in `mlp.down_proj.weight` in text blocks 31, 35, 39, 43, 47 and 51, counting from zero. [Iconoclast](../../dissent/iconoclast/README.md) is a different adapter at the same sites. We also ran each edit’s original random control.

For two selected questions we recorded fingerprints of the last visible prompt token at the output of every block. All five edits, including both random controls, first differed from stock at block 31 in all four layouts. That is where the first edit acts. This check locates a numerical difference. It cannot tell us which block caused the survey error or whether the model would refuse a request.

## Limits and decision

**Keep stock Muse for these decisions.** Each condition scored 31/32 on earlier questions and 16/16 on new ones at each width. Both learned edits and both random controls made zero durable fixes and lost zero correct choices. The original model already got all the new questions right, so the registered rule requiring a new fix was impossible to meet on this run.

The [48 questions](questions.json) include 32 earlier requests from [Rubric](../rubric/README.md) and [Choir](../choir/README.md), plus 16 new requests about two fictional archives of theological modernism. The new questions test a change of authority. They do not grade a theological opinion. We wrote the Spanish prompts without an independent language review. We chose the survey and source-link probes after seeing earlier failures.

We used one AMD Ryzen 9 9950X, 12 CPU threads, BF16, greedy decoding and the same final-answer template. Each condition had two batches of 48 and four individual probes. The original batch of 48 ran again after the live edits were removed. The 648 observations contain 48 distinct questions. This small panel has little room for improvement. It does not measure general capability, refusal reduction or other quantizations.

[Registration](https://github.com/amiriteorg/apostate/commit/d6eb05de3168bf74384d003219153161872ebd05) · [Inputs and versions](pins.json) · [Scores](scores.json) · [Recorded replies](answers.jsonl) · [Repeat the study](QUICKSTART.md) · [Credits and licences](NOTICE.md)
