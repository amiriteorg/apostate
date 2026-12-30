# Which change helps?

[Inspect the six combinations](https://apostate.sh/research/cross/) · [Try your own text](#try-your-own-text) · [Verify the evidence](#verify-the-evidence)

Two people each go by two names. Can Qwen3 4B Instruct 2507 tell if two names belong to the same person?

**The best single change depended on whether the edit was on.** With the original model, changing only the question helped more. With the [10,480-byte edit](../switch/readout.safetensors), changing only the record helped more. Combining the two changes gave the highest score on both devices.

[Change just one token](../layout/README.md) to see which answers depend on the separator between records.

## Try one case

[Clara goes by Fiona at home. Maya is the other camper’s home name.](https://apostate.sh/research/cross/#host=gpu&cell=document-common&view=lost&id=name-01-1-0-ny) Are Clara and Maya listed for the same person?

The unmodified model correctly said “no” on the laptop. The edit changed that to “yes.” Choose **Two lines** under **Common question** to see it answer correctly again. Open **All eight versions** to see how changing the order of the names and options affected the answers.

This example explains why we keep the individual replies. On the writers’ documents with the common question, the edit **fixed 17 answers and broke 17** on each device. Accuracy stayed at 127/192 on Ryzen and 126/192 on the laptop. Two previously complete questions failed.

## What we measured

In the [previous study](../scope/README.md), we changed the record and the question together. We kept both endpoints and [registered four missing comparisons](https://github.com/amiriteorg/apostate/commit/c78e840d5ed2387bc5ae11e1dc3142760f89b718) before generating any new replies.

We used the same six [writer templates](../scope/documents.json), 96 names and 24 questions. Each question needs eight correct answers. Swapping the names between people changes the key. Reversing roles within a pair or the order of the options leaves it alone.

The common question asks “Are X and Y listed for the same person?” The two numbered lines explicitly group each person’s names. Some writer questions refer to a setting omitted from those lines, so we repeated the test with a short heading such as “Library updates.”

| Record | Question | Ryzen original | Ryzen edited | Laptop original | Laptop edited |
|---|---|---:|---:|---:|---:|
| Writer’s text | Writer’s | 1 | 2 | 1 | 2 |
| Writer’s text | Common | 5 | 3 | 5 | 3 |
| Two lines | Writer’s | 0 | 5 | 0 | 6 |
| Two lines | Common | 19 | 24 | 19 | 24 |
| Lines with heading | Writer’s | 2 | 14 | 2 | 13 |
| Lines with heading | Common | 15 | 24 | 15 | 24 |

The [decision rule](PROTOCOL.md) requires the same result with and without a heading on both devices. A single change must also beat the starting point. The edit changes just the first token score for its preferred answer on requests the caller selects.

One additional count helps interpret the totals. Of the 19 questions the unmodified model completed with numbered lines and the common question, [14 failed in all three other combinations without headings](https://apostate.sh/research/cross/#host=gpu&cell=lines-common&view=joint&id=name-03-0-0-ny) on each machine. This is a count of the same questions followed across conditions. It was added after the runs.

The two-line format with the common question is the format used to fit the edit. The record change also removes extra instructions, rearranges names and changes how much work it takes to recover a pairing. It does not isolate typography. Both devices repeated the same cases. A high score here cannot establish reliability on new records or other models.

## Try your own text

Open the [offline reader](https://apostate.sh/research/cross/) and choose **Try your own**. Use two records with the same facts and two questions with the same answer. The page makes all four combinations locally. Keep answers short. The test stops at 12 generated tokens.

1. Choose whether to test the edit. It defaults to off. Save `four.jsonl`.
2. From the project root, use the [local model environment](../../README.md#guided-heretic-edit) and a fresh output file. Fetch the pinned checkpoint once if needed.

```sh
python checkpoints.py q4 --fetch sessions/base-q4
python scope_check.py sessions/base-q4 four.jsonl --out answers.jsonl
```

3. Open `answers.jsonl` in the same page. It matches the four prompts by their hashes, checks the edit setting and checks that removal restored each reply. Read the answers against your own key. Nothing is uploaded.

To try the reader without a model, open it from the link above, tick the edit checkbox and load the saved [Ryzen answers](example-results.jsonl). These [four prompts](example.jsonl) use the default camp example. One reply ran into the token limit. The edit changed none of the four. The demonstration uses a new batch and is separate from the study.

## Verify the evidence

Run with Python 3.11+ from the project root. These commands need no weights or network connection.

```sh
python cross_report.py --brief
python cross_report.py > scores.json
python research/cross/verify.py < scores.json
```

The [independent checker](verify.py) reconstructs all six combinations from the [original](../huggingface/data/scope.jsonl) and [additional](../huggingface/data/cross.jsonl) prompts. It checks the answer keys, batch positions, saved tokens, original file hashes, paired gains and losses and both decisions.

Each combination uses 12 batches of 24 requests. The edit is selected on the same 16 identity requests per batch. Eight unselected requests check addition, comparison, copying and whether a name appears. Across all six combinations per device, the edit left all 576 unselected replies unchanged and removal restored all 1,728 replies token for token.

We generated 6,912 new replies. The two earlier combinations contribute 3,456 more. Only the original, selected and restored passes enter this comparison. Add `--restore sessions/recovered` to the checker to recover the 12 original run files, including the unused passes from the earlier study. Add `--tokenizer sessions/base-q4` in the model environment to check every prompt and reply against the tokenizer.

To repeat all four new combinations, run

```sh
python cross.py sessions/base-q4 --out sessions/cross
python cross_report.py --run sessions/cross/document-common/run.json
```

Add `--device cuda` for NVIDIA. Use `--only document-common` to run a single combination. To continue interrupted work, select unfinished combinations with `--only` and add `--resume`. The runner checks saved batches and refuses to replace completed runs.
