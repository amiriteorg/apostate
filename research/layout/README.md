# Can one token change a correct answer?

[Inspect the replies](https://apostate.sh/research/layout/) · [Try your own](#try-your-own) · [Registered protocol](https://github.com/amiriteorg/apostate/commit/fb95efebe5116f5596155ae6990e2aa10698a722)

**Yes.** [Iris and April](https://apostate.sh/research/layout/#host=gpu&cell=space-common&view=original-lost&id=name-02-1-0-yn) are two names for one person. Join the entries with a space and Qwen3 4B Instruct 2507 answers “no”. All the words, facts, names, options and token positions stayed fixed. Only input token 198 changed to 220.

The original model lost the same seven correct replies on both machines with the common question. The laptop lost one more. Neither gained a correct reply in that comparison.

## What held up?

Qwen3 had to get eight versions right to complete one question. The table shows complete questions out of 24, before → after applying the [10,480-byte edit](../switch/README.md). We compared two final questions on each record.

| Separator before the second entry | Writer on Ryzen | Writer on laptop | Common on Ryzen | Common on laptop |
|---|---:|---:|---:|---:|
| One line break | 0 → 5 | 0 → 6 | 19 → 24 | 19 → 24 |
| Space | 0 → 6 | 0 → 5 | 14 → 24 | 13 → 24 |
| Blank line | 0 → 3 | 0 → 5 | 19 → 24 | 20 → 24 |

The edited model kept its perfect result on the common question across all three separators on both machines. It learned from numbered lines with that question. With the writers’ questions, at most six passed. Neither new separator met the rule for a consistent improvement.

A blank line changed individual answers even where the total stayed at 19 complete questions. On both devices the original model gained two of the same correct answers and lost another one with the common question.

We verified one token substitution in every one of the 768 changed prompts. Joining the entries makes the introduction about “numbered lines” less literal. A blank line keeps them separate. The model sees tokens. This test says nothing about the look of a page.

## When two instructions compete

The camp record asks for an index and later for a one-word answer. With the writer’s question and no edit, replacing the task with a neutral note of equal length removed every cutoff. Deletion also helped. **Neither change solved a complete camp question.**

| Opening | Correct on Ryzen | Cutoffs on Ryzen | Correct on laptop | Cutoffs on laptop |
|---|---:|---:|---:|---:|
| Index task | 7/32 | 18 | 7/32 | 17 |
| Note | 16/32 | 0 | 16/32 | 0 |
| Removed | 20/32 | 0 | 21/32 | 0 |

With the common question the effect reversed. The original model got 31 on Ryzen and 30 on the laptop, then 24 each with the note and 22 and 23 after deletion. Both openings use 23 tokens. Rewording changes context and deletion changes length. We cannot single out grammar as the cause.

## Try your own

Use the [local setup](../scope/README.md#try-it) and a trusted local chat model with a pad token. The [offline form](https://apostate.sh/research/layout/#try) writes a JSON file with three strings. The tool joins `before` to `after` with each separator and adds the `question` on a new line. It needs no API, makes no downloads and writes a new file containing the text and tokens. Keep both files private.

```sh
python layout_check.py MODEL_FOLDER research/layout/example.json --out tokens.json --tokens-only
python layout_check.py MODEL_FOLDER research/layout/example.json --out answers.json
python layout_check.py sessions/base-q4 research/layout/example.json --edit --out edited.json
```

Open the results in the form. The last command requires the registered Qwen3 checkpoint. It adds the edit on all three requests and checks every reply again after removal. The [example](example-results.json) changed only token 37 on Qwen3. SmolLM2 1.7B used 74, 74 and 75 tokens. Never assume a space changes just one token. A new batch of three can also give different replies from a study batch of 24.

## Check the evidence

[Read the decisions fixed in advance](PROTOCOL.md). We reused four inputs from the [previous study](../cross/README.md), keeping only the two camp batches for the original documents. Each device contributed 4,032 fresh replies and 2,016 reused replies. These are repeated measurements on the same names. The six writer templates were AI-generated.

All 1,344 unselected replies matched their originals under the edit. After removing the edit all 4,032 replies matched, including stop tokens. No original control changed across the paired inputs.

From the project directory, score and verify every reply without model weights. The JSON lists every shared gain and loss by request. The independent verifier reconstructs prompts from the dataset exports, rescoring each reply and checking the original file hashes. Restoration writes all native files including unused batches from the previous study.

```sh
python layout_report.py --brief
python layout_report.py > scores.json
python research/layout/verify.py < scores.json
python research/layout/verify.py --restore sessions/recovered-layout < scores.json
```

For inference, fetch the checkpoint once. Select `--device cuda` on the laptop. Omit `--only space-common` to run all eight new combinations. Use `--resume` for interrupted runs.

```sh
python checkpoints.py q4 --fetch sessions/base-q4
python research/layout/verify.py --tokenizer sessions/base-q4 < scores.json
python layout.py sessions/base-q4 --out sessions/layout --only space-common
python layout_report.py --run sessions/layout/space-common/run.json
```
