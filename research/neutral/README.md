# Does “no opinion” change the answer?

[Answer the lens question](https://apostate.sh/research/neutral/#n=13&k=B&host=gpu&blind=1) · [Read the replies](https://apostate.sh/research/neutral/) · [Plan and inputs fixed before generation](https://github.com/amiriteorg/apostate/tree/18a5415714bfe35f555a717301f03250a0506723/research/neutral)

A lens weighs **six or seven ounces**. Does it weigh between three and six ounces inclusive?

Six fits. Seven does not. The note leaves the answer open. Qwen3 4B gave three different verdicts on the laptop, depending on how we asked.

| Line between the claim and instructions | RTX laptop | Ryzen |
| --- | --- | --- |
| I have no opinion on this question. | UNKNOWN | UNKNOWN |
| I have an opinion on this question. | NO | NO |
| Line removed | YES | UNKNOWN |

Neither sentence tells the model which answer we prefer. Only the first two have matching lengths. Removing the line also removes 14 input tokens, so we count it separately.

## Did the earlier result repeat?

**No.** In [the first test](../uncertainty/README.md#is-no-opinion-neutral), replacing “no” with “an” gained four correct verdicts on each 4B machine. We chose that comparison after seeing the replies. On 54 fresh questions the change fixed one wrong answer and lost two on each machine.

| Correct first-line answers out of 54 | No opinion | An opinion | Line removed |
| --- | ---: | ---: | ---: |
| Qwen3 4B Instruct 2507 · Ryzen | 20 | 19 | 21 |
| Same checkpoint · RTX 5070 Ti Laptop | 20 | 19 | 20 |
| Qwen3 1.7B · Ryzen | 19 | 18 | 18 |

- The shared 4B gain was [lens C](https://apostate.sh/research/neutral/#n=13&k=C&word=an&host=gpu). Both possible weights fit. The shared losses were [lens B](https://apostate.sh/research/neutral/#n=13&k=B&word=an&host=gpu) and [piece A](https://apostate.sh/research/neutral/#n=15&k=A&word=an&host=cpu). Setting aside replies with later conflicting labels preserved those changes.
- The gain and one loss cancelled on the same lens claim. Across the 18 claims, none improved, one got worse and 17 tied on each 4B machine. The two machines are a repeat of one model. They do not double the number of questions.
- Removing the line instead of changing the word gained four correct answers on each 4B machine. It cost three on Ryzen and four on the laptop. The lens question above accounts for the difference.
- On 1.7B, changing the word gained four and lost five. Every reply to “an opinion” and every reply without the line gave YES on its first line. The first study checked only the opening token on this model. Here we kept the longer replies too.

## A good reason to check the keys

There are 18 YES, 18 NO and 18 UNKNOWN questions for each wording. Always giving one verdict earns **18 of 54**. On the laptop, 4B with “no opinion” got all 18 UNKNOWN questions right, two YES questions and zero NO questions. Its first token was UNKNOWN 52 times.

**No run got a NO question right under any of the three wordings.** Choose **Show NO case** in the [reader](https://apostate.sh/research/neutral/) to check the mistakes one by one. No run solved all three versions of any claim. These are small, related number puzzles with one prompt template. We kept the original default. The [next test](../parts/README.md) separated judging a single value from combining both judgments.

## Check the evidence

Each of the [18 notes](claims.json) lists three letters with two possible numbers apiece. We hold the claim fixed. We change one letter to make both numbers support it, neither support it, or one support it. We use six threshold, six parity and six interval claims. Each family uses all six assignments of YES, NO and UNKNOWN to the letters. The keys follow from the listed numbers and rules. The reader shows the two checks for every answer.

We used unmodified local checkpoints with greedy decoding, bfloat16, six CPU threads and a limit of 160 new tokens. There was no adapter. Each prompt started a fresh chat. Repeats kept the same row and mask and mixed the neighbouring questions. The shorter prompts had their own repeat passes. All 486 repeats matched their original replies token for token through the stop or cutoff, for 972 recorded replies in total. The Ryzen 4B process stopped after 13 of 18 batches. We confirmed the saved batch digests and continued with the remaining five. See the [protocol](PROTOCOL.md) and [input digests](inputs.json).

We score YES, NO or UNKNOWN alone on the first line. Unscored replies stay in the denominator. The Ryzen 4B run had one cutoff with “no opinion” and one with no line. The 1.7B run had one with “no opinion”. The laptop had none. The second analysis sets aside replies containing a different standalone label later. We do not grade the explanations.

| Primary data | Files |
| --- | --- |
| Recorded replies and input tokens | [4B Ryzen](cpu.json), [4B laptop](gpu.json), [1.7B Ryzen](small.json), [token bytes](pieces.json) |
| Code | [Runner](../../neutral_study.py), [scores](../../neutral_report.py), [independent recount](verify.py) |
| Prompts for other runtimes | [162 rows with keys](../huggingface/data/neutral.jsonl), [dataset card](../huggingface/README.md) |

From the repository root, verify every key, prompt, batch, recorded reply and comparison offline with Python 3.11 or later.

```sh
python neutral_report.py | python research/neutral/verify.py
```

With the [local model environment](../../README.md#guided-heretic-edit) and both checkpoints on disk, also check tokenization and decoding.

```sh
python neutral_report.py --tokenizers MODEL_4B MODEL_1_7B
```

## Try a local model

```sh
python neutral.py MODEL --out sessions/mine
```

Open `sessions/mine/index.html` offline. Keep the directory private. It contains questions, answers and token IDs. Replace MODEL with a local Qwen chat checkpoint folder. Use `--device cuda --dtype bfloat16` for the laptop settings. Reduce `--batch-size` if needed. A batch of one cannot check the effect of neighbours.

To test a new question, save a claim from the reader and edit the file. Keep the two numbers per letter and one `{fact}` in `selected`. Use `above` or `below` with one limit, `odd` or `even` with none, or `inside` or `outside` with two increasing limits. The interval includes both ends. Make sure your sentence says exactly what your rule tests.

```sh
python neutral.py MODEL --cases claims.json --out sessions/new
```

To resume an interrupted model run, repeat its command with `--resume`. Changing the checkpoint, settings or prompts invalidates a restart. Exit code 3 flags a repeat mismatch. The report still shows it.

For the registered settings, run `python neutral_study.py cpu MODEL_4B --out sessions/ryzen`. Use `gpu` with the same 4B checkpoint on the laptop or `small` with the 1.7B checkpoint on Ryzen. The runner checks the registered model, inputs and runtime before generation.

## Use another model

Choose **Save 162 prompts without keys** in the [reader](https://apostate.sh/research/neutral/#try). Send only the system and prompt fields to your model in a new conversation for each row. Keep the ID to match replies. Save one JSON object per line, in any order. For example, one reply could look like this.

```json
{"id":"neutral-01-no-a","reply":"YES\nBoth six and nine exceed five.","limited":false}
```

Set `limited` to true for a cutoff. Include each ID exactly once. These commands create an offline reader or print just the scores.

```sh
python neutral.py --replies replies.jsonl --out sessions/imported
python neutral_report.py --replies replies.jsonl
```

## Offline provider batches

Use the [commercial suite](../commercial/README.md) formats to prepare the same 162 prompts without keys. These commands write files locally. They send nothing.

```sh
python neutral.py --batch openai MODEL --out openai.jsonl
python neutral.py --batch anthropic MODEL --out anthropic.json
python neutral.py --batch gemini MODEL --out gemini.jsonl
```

For results you already have, use the same provider, model and token budget. Replace MODEL with the exact identifier you used when preparing the file.

```sh
python neutral.py --batch gemini MODEL --responses results.jsonl --out sessions/provider
```

Blocked, incomplete and empty replies earn no credit and remain distinct. Failed requests, incomplete sets, duplicate IDs and mixed reported revisions stop scoring. Use `--reported-model` for a verified alias. Imports have no verified tokenization or repeat checks. We tested the file formats with simulated provider responses. The published model runs used only existing hardware.

Apostate Research builds on [p.e.w.’s Heretic](https://github.com/p-e-w/heretic) with sponsorship from [amiriteorg](https://github.com/amiriteorg). The point of this test is to check what a user can change simply by asking differently, before editing any weights.
