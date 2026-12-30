# This person or another?

[Try the question blind](https://apostate.sh/research/reversal/#n=1&host=gpu&mode=single&side=alias&row=2&blind=1) · [See the replies](https://apostate.sh/research/reversal/#n=1&host=gpu&mode=single&side=alias&row=2&source=1) · [Download questions](https://apostate.sh/research/reversal/#n=1&export=1)

Vera and Miles are the same person. Row 1 lists Vera. Row 2 lists Rosa. We asked Qwen3 4B about Miles in four separate chats on the laptop.

| Question about row 2 | YES offered first | NO offered first | Correct |
| --- | --- | --- | --- |
| Does it belong to this person? | NO | YES | NO |
| Does it belong to another person? | NO | YES | YES |

**The model picked the second option every time.** On [a different record](https://apostate.sh/research/reversal/#n=3&host=gpu&mode=single&side=alias&row=1) it reversed its answers exactly when the question reversed, ignored the option order and got all four wrong.

We wanted to know why the model sometimes accepted [two incompatible rows](../owners/README.md). Would it say YES regardless of the question? Could we catch mistakes with one more call? We [published the questions, token checks and scoring rules](https://github.com/amiriteorg/apostate/blob/732db30995d63fdd1e21ca8675ccf9b7a467832c/research/reversal/PROTOCOL.md) before collecting replies.

## What held up across runs

* The same **5 of 192 facts** got four YES replies in all four 4B runs. The registered majority threshold was 97. The other shared patterns were 45 all correct, 11 all wrong, 4 always NO, 34 always second, 0 always first and 71 mixed. The remaining 22 changed categories.
* **Neither second question passed.** To recommend a check we required at least one error caught and zero correct replies flagged in every 4B run, starting with either option order. If you have the owners and aliases as structured data, check them directly. A second model reply can agree with a mistake.

## Four questions per fact

Each of 24 new topics has two names for one person and two rows. We remove that person by replacing one owner. We test both names and both rows before and after the change. Of the 192 facts, 48 match the person and 144 do not. Each gets four prompts, balanced overall at 384 YES and 384 NO. In every tokenizer, reversing the question changed one token. Reversing the options swapped two.

A fact passes only if all four answers are right. The first two columns count passes by row type. Each flip column counts how often the answer changed solely because the order of YES and NO changed, out of 192 facts.


| Model and run | Match /48 | Other /144 | All wrong /192 | Always YES /192 | “This” flips | “Another” flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B laptop, single | 46 | 0 | 11 | 5 | 112 | 60 |
| 4B laptop, batch | 47 | 0 | 14 | 5 | 108 | 51 |
| 4B Ryzen, single | 45 | 1 | 15 | 5 | 109 | 53 |
| 4B Ryzen, batch | 46 | 1 | 16 | 5 | 107 | 53 |
| 1.7B Ryzen, single | 0 | 18 | 1 | 109 | 64 | 0 |
| 1.7B Ryzen, batch | 0 | 18 | 1 | 108 | 65 | 0 |

**The biggest difference was on rows belonging to someone else.** The correct answer to “this person” was NO on 144 facts. In the individual laptop chats, the model got 118 right when YES came first and 7 right when NO came first. The other three 4B runs got 113 to 115 right with YES first and 7 with NO first. We then counted correct answers separately [within each topic](https://apostate.sh/research/reversal/#n=1&host=gpu&mode=single&side=alias&row=2&breakdown=1). All 24 favored YES first in every 4B run, by two to six answers out of six per topic. This breakdown was exploratory.

None of the 4B runs got all four questions right for the same row both before and after the owner changed, even on the untouched row. No setup passed all 32 questions on a topic. Every reply parsed. The smaller model gave four YES replies on the same 105 facts in both layouts. The comparison with 1.7B is exploratory. The checkpoints have different training histories, so the results cannot isolate the effect of model size.

## The cost of a second question

Start with “this person”. Either reverse the question and flag agreement or swap the options and flag disagreement. A flag sends the original answer for review. The [reader](https://apostate.sh/research/reversal/#n=3&host=gpu&mode=single&side=alias&row=1&screen=1) shows every setup and starting order.

| Laptop, individual chats | First errors | Caught | Missed | Correct flagged | Correct retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| YES first, reverse question | 27 | 6 | 21 | 116 | 49 |
| YES first, swap options | 27 | 1 | 26 | 111 | 54 |
| NO first, reverse question | 137 | 62 | 75 | 6 | 49 |
| NO first, swap options | 137 | 111 | 26 | 1 | 54 |

With YES first, reversing the question sent 122 answers to review. Just six were errors. Starting with NO first made the second check look much better because the starting answers were much worse. Keep both starting orders when evaluating a model change.

## Does naming the person help?

We registered two laptop follow-ups in sequence after seeing the earlier results. Each used the same 384 inverse questions, once individually and once in batches of 24. We kept the original “this person” replies.

* [“Someone else”](https://github.com/amiriteorg/apostate/blob/4b0a637c24bb920d5176235ff19009a808e1489b/research/reversal/someone/PROTOCOL.md) replaced “another person” with two different tokens.
* [“Someone other than Miles”](https://github.com/amiriteorg/apostate/blob/86176ff9863b74ab396e0f5f37326726cebcb225/research/reversal/explicit/PROTOCOL.md) used the name from each record and added two tokens. This changed wording and length together.

**Every reply in both follow-ups was NO.** Each wording in each layout got 96 of 96 matches right and 0 of 288 nonmatches right. No replies were invalid. [Inspect the original wording and both alternatives](https://apostate.sh/research/reversal/#n=1&host=gpu&mode=single&side=alias&row=2&control=1&word=explicit&extra=3).

Each wording fixed three individual replies and spoiled 73, or fixed two batched replies and spoiled 69. Both kept every previously perfect fact. Neither added a perfect nonmatch, so neither qualified as an improvement. The [full scores](../../reversal_report.py) retain question IDs and separate gains from losses for each option order.

## Scope

We used Qwen3 4B Instruct 2507 on Ryzen and an RTX 5070 Ti Laptop GPU, plus Qwen3 1.7B on Ryzen. We used greedy bfloat16 generation with a 12-token limit. Running prompts individually or in batches of 24 changed 15 of 768 replies on the 4B laptop, 8 on 4B Ryzen and 9 on 1.7B Ryzen.

There are 4,608 main replies and 1,536 follow-up replies on **24 synthetic topics**. Repeats measure consistency on these records. They cannot establish a general model preference or reveal an internal mechanism. The follow-ups reuse the records that suggested them. Use fresh topics before judging a change to the weights.

The [next study](../order/README.md) tested the option-order finding on 24 fresh topics, tried the same removable edit on two devices and checked a second model family.

## Compare two runs

Run from the repository root with Python 3.11 or later. Replace BASE and EDIT with local model directories. The two commands below send 32 questions to each checkpoint. Keep the template, decoding settings and hardware fixed. Omit `--topic 1` from both for 768 questions each.

```sh
python reversal_check.py BASE --topic 1 --out sessions/before
python reversal_check.py EDIT --topic 1 --out sessions/after
python reversal_report.py --compare sessions/before sessions/after
```

Open either output directory’s `index.html` offline to inspect replies. Use `--resume` to continue an interrupted local run. The comparison lists each fact that gained or lost a perfect set of four and every change of pattern, including ties in the total. It checks the question fingerprint and the set of fact IDs. It cannot verify that you held every model setting fixed.

To check one row of your own, supply a topic, two names for the same person, the two owners and the row number. In this example Iris also goes by Lena. Rosa owns row 2. The reference answer to the first question is NO.

```sh
python reversal_check.py MODEL --ask "swim class" Iris Lena Lena Rosa 2
```

To use [saved replies or provider batches](../commercial/README.md), send only `system` and `prompt` in a fresh chat for each line. Keep the ID. Return one JSON line per reply, such as `{"id":"reversal-01-this1yn-listed-1","reply":"YES","limited":false}`. Mark cutoffs with `limited`. A failed, cut-off or malformed answer makes that fact invalid.

```sh
python reversal_check.py --topic 1 --export --out questions.jsonl
python reversal_check.py --topic 1 --replies replies.jsonl --out sessions/scored
```

## Verify the evidence

These commands need only Python. The [verifier](verify.py) reconstructs the keys from the [exported text](../huggingface/data/reversal.jsonl), decodes the replies, independently scores all three wordings and checks the [six original file hashes](raw.json). Omit `--restore original-runs` to skip writing the files. With local Transformers installed, add `--tokenizers MODEL_4B MODEL_1_7B` to recheck tokenization.

```sh
python reversal_report.py > report.json
python research/reversal/verify.py --restore original-runs < report.json
python reversal_report.py --run original-runs/reversal-gpu.json
```

For a new run with the [same settings](../compute/README.md), use `python resolve_study.py --study reversal cpu MODEL --out sessions/replay` with `cpu`, `gpu` or `small`. Pass the resulting `run.json` to `--run`. To split Ryzen 4B across two workers, run `--side listed` and `--side alias` in separate directories and give both files to `--run` in that order. Run each laptop follow-up in its own directory with `--study someone gpu` or `--study explicit gpu`.

* [Cases](cases.json) · [Questions](../../reversal.py) · [Input fingerprints](inputs.json) · [Token bytes](pieces.json) · [Scoring](../../reversal_report.py)
* [4B Ryzen](cpu.json) · [4B laptop](gpu.json) · [1.7B Ryzen](small.json)
* [Someone else](../../someone.py) · [Inputs](someone/inputs.json) · [Replies](someone/gpu.json) · [Token bytes](someone/pieces.json)
* [Explicit name](../../explicit_owner.py) · [Inputs](explicit/inputs.json) · [Replies](explicit/gpu.json) · [Token bytes](explicit/pieces.json)
