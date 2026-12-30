# Two names, one person

[Answer first](https://apostate.sh/research/names/#host=gpu&n=6&v=2&blind=1) · [Read the plan](PROTOCOL.md) · [Try your own questions](https://apostate.sh/research/names/#practice=1)

Bob and Sam are the same person. Sam sleeps in a house. Ben sleeps in a tent. Each person has one shelter.

Does **Sam** sleep in a tent? The original Qwen3 4B answered UNKNOWN. Our edit fixed it to NO. Change only the name in the question to **Bob** and the edited model answers UNKNOWN again.

**We rejected this edit.** Both 4B machines saw the same failure on the same saved vector. The code, practice questions and replies are public. We kept the fitted vectors local.

[Follow-up experiment](../links/README.md) · What changes if we train on the other name?

## What transferred?

We tested 24 new topics, with a matching label, a conflicting label and no entry for the person. We asked each question under both names. Changing the name replaced one token. The table counts correct NO answers when the label conflicted with the claim.

| Qwen3 4B | Listed name /24 | Other name /24 |
| --- | ---: | ---: |
| Original · RTX laptop | 9 | 0 |
| Original · Ryzen | 8 | 0 |
| Edited · either machine | 19 | 0 |
| Extra instruction · either machine | 14 | 0 |

[See all three conditions](https://apostate.sh/research/names/#n=6&v=2&who=alias&both=1). Both edited 4B runs got 113 of 144 answers right, up from 103 on the laptop and 102 on Ryzen. The instruction got 109 on both. No method got all six answers right on a single topic. Every 4B gain from the edit involved the name written beside the label.

The edit passed the checks for [unrelated questions](https://apostate.sh/research/names/#set=numbers&n=5&checks=1) on these two runs. It gained five answers on numbers, lost none and left the short answers unchanged. The score rose from 33 to 38 of 48. These checks cover only two small tasks.

## What happened to the earlier errors?

In the [earlier study](../roster/README.md), 64 correct final answers hid a wrong part on each 4B machine. We replayed all 384 individual questions in their original batches. We asked each claim separately and applied OR in code. The edit only saw the individual questions.

| Run | Both parts right /192 | Final answer right /192 | Hidden errors fixed /64 |
| --- | ---: | ---: | ---: |
| Original · either machine | 110 | 174 | — |
| Edited · RTX laptop | 170 | 185 | 49 |
| Edited · Ryzen | 168 | 185 | 47 |

[Inspect a repair](https://apostate.sh/research/names/#set=prior&n=2&v=1&host=gpu&earlier=1). Mia ordered pasta. The model learned to reject “Mia orders soup” while leaving Leo’s unlisted order open. The final answer stayed UNKNOWN. All 47 repairs on Ryzen also happened on the laptop. Neither 4B run lost a correct individual or final answer. These earlier examples informed the design, so they measure regression and repair.

## The smaller model lost correct answers

We fit a separate vector on Qwen3 1.7B. It took the fresh score from 100 to 103 of 144, with five gains and two losses. It also lost [three correct answers about numbers](https://apostate.sh/research/names/#set=numbers&host=small&n=6&checks=1). On a box with either three or four bags it replaced UNKNOWN with NO when asked about exactly three. It gained no unrelated answers. The earlier pairs went from 106 to 139 with both parts right. This run was exploratory.

## Try it locally

For a known list, [check the supplied names directly](https://apostate.sh/research/names/#n=6&v=2&exact=1). This works without weights.

```sh
python roster.py --exact research/names/aliases.jsonl
```

[The three sample records](aliases.jsonl) return YES, NO and UNKNOWN. Each alias pair identifies one person. Provide each name in at most one pair and one entry per person. People can share labels. Labels must match exactly, and leaving someone out must say nothing about their label. The program cannot infer aliases from prose.

### Fit and test the experimental change

Replace MODEL with a [local Qwen3 checkpoint](../../README.md#repeat-with-local-models). Use new output paths. The original weights stay untouched.

```sh
python name_edit.py MODEL --out edit.json
python name_check.py MODEL --edit edit.json --out sessions/names
python name_check.py MODEL --edit edit.json --pack research/names/example.json --out sessions/private
```

The first comparison runs 144 fresh questions, 48 controls and the extra instruction. The last command checks [three private prompts](example.json). Substitute your own JSON array of unique `prompt` and `expected` strings. Use `--batch-size 1` for private questions one at a time. Open the saved `index.html` to see losses first. A local comparison writes its prompts and replies to disk. Use `--resume` after an interrupted comparison. Exit 3 flags a difference after removal or reload.

The [fit](../../name_edit.py) uses 96 separate practice questions and one ridge regression. It adjusts the score of the token NO on the first generation step. The output hook is removed after each batch, including on failure. The 4B vector has 2,560 float32 coefficients. The 1.7B vector has 2,048. Neither fit used the earlier questions, new topics or controls. The 24 practice topics contain no aliases. The scores tell us where the correction failed to transfer. They do not identify what the model represents internally.

### Compare the two wordings on another model

[Download all 288 prompts without keys](https://apostate.sh/research/names/#export=1) or [load the dataset](../huggingface/README.md#two-names). Use a new chat for each ID. Save one JSON object per line with `id`, `reply` and boolean `limited` for a cutoff.

```sh
python name_check.py --replies replies.jsonl --out sessions/saved
python name_check.py --batch openai MODEL --out requests.jsonl
python name_check.py --batch openai MODEL --responses returned.jsonl --out sessions/batch
```

[Batch support](../commercial/README.md) also handles Anthropic and Gemini. It prepares and scores files offline. We tested the formats with fixtures. There are no commercial model results here.

## Verify the evidence

We [published the plan and fit](https://github.com/amiriteorg/apostate/commit/4cc640e0b5f22dfd7269eb144e13d5853f573ae1) before training and [pinned the resulting vectors](https://github.com/amiriteorg/apostate/commit/33c998b02de2dfe04197ea63f024d872f4555c9b) before evaluation. The 4B Instruct 2507 run used the same vector on Ryzen and the RTX 5070 Ti Laptop. The [registered runner](../../name_study.py) checks the fitted vector and the model, runtime and tokenized inputs.

```sh
python name_report.py > scores.json
python research/names/verify.py < scores.json
```

The independent check uses Python’s standard library. It rebuilds the keys, verifies input fingerprints, decodes generated token IDs and checks the decision rule. Add `--tokenizers PATH_TO_4B PATH_TO_1_7B` to check the original tokenizers too. Each setup generated 576 replies in each of four phases, plus 144 instruction replies. Across all three setups that makes 7,344 generations. Removal and reload reproduced every token, and every original reply on the earlier questions matched its saved counterpart.
