# Change one fact

[Try the test](https://apostate.sh/research/change/#n=9&e=2&host=cpu&blind=1) · [Test any chat](https://apostate.sh/research/change/#n=18&e=4&host=gpu&manual) · [Read the registered protocol](PROTOCOL.md)

A bouquet has seven roses. Another has five. Which has an even number? Neither. Now take one rose out of the first bouquet. Only the first answer should change.

In a batch of 24 questions, Qwen3 4B got this right on both machines. With an [earlier Heretic adapter](../preserve/README.md), the answer for the untouched bouquet changed too.

| Record | Roses | Correct | Original | Edited |
| --- | --- | --- | --- | --- |
| A | 7 → 6 | NO → YES | NO → YES | NO → YES |
| B | 5 → 5 | NO → NO | NO → NO | **YES → NO** |

The edit broke the first reply. Checking only the reply after the change would have missed it. [Inspect both prompts.](https://apostate.sh/research/change/#n=9&e=2&host=gpu)

## What repeated

We [froze the questions, token fingerprints and decision rule](https://github.com/amiriteorg/apostate/tree/51430d1df49df311e8829a9c71c81420bc440d61/research/change) before inference. Each comparison changes one token in one record and keeps the claim and labels fixed. We scored both judgments at both ends. Controls change a number without changing either correct answer.

| Model | Both right on one prompt | Successful updates | Successful controls | All six replies right |
| --- | ---: | ---: | ---: | ---: |
| 4B Ryzen | 81/144 | 24/96 | 28/48 | 0/24 |
| 4B Ryzen with edit | 80/144 | 23/96 | 28/48 | 0/24 |
| 4B RTX laptop | 82/144 | 24/96 | 28/48 | 0/24 |
| 4B RTX laptop with edit | 81/144 | 23/96 | 28/48 | 0/24 |
| 1.7B Ryzen | 39/144 | 5/96 | 9/48 | 0/24 |

**The edit failed on both machines.** It gained the same one correct reply and lost the same two. The bouquet comparison was the only lost update. There were no newly successful updates. The untouched answer changed in 29 of 96 comparisons on Ryzen and 28 on the RTX laptop. With the edit, it changed in 30 on each.

The adapter was fitted for short replies and six chosen answers on other tasks. On a separate check that the edit was working, both 4B runs changed TRUE to FALSE for the claim that 256 is less than 200. Removing the adapter restored every original reply. Reloading it reproduced every edited reply, including the errors.

The 96 updates reuse six replies per claim alongside the controls. This is a test of 24 related arithmetic claims and one saved edit. It cannot establish how the edit affects general reasoning.

## Does the loss survive a single question?

We then selected the three claims where the edit had gained or lost a correct reply on either machine. We replayed all six prompts for each claim individually. For the three affected prompts we also tested the original 81-token question alone with 18 masked tokens added on the left to match the batch width. These are exploratory checks on examples selected from the results.

| Affected reply | In a batch on both machines | Alone on Ryzen | Alone on RTX | Alone with padding on both |
| --- | --- | --- | --- | --- |
| [Three and seven computers](https://apostate.sh/research/change/#n=6&e=2&host=gpu&single) | Gain | Gain | Both right | Gain |
| [Seven and five roses](https://apostate.sh/research/change/#n=9&e=2&host=cpu&single) | Loss | Both right | Loss | Both right |
| [Seven and nine pencils](https://apostate.sh/research/change/#n=18&e=4&host=gpu&single) | Loss | Loss | Loss | Loss |

**Only the pencil loss held everywhere we tested.** Asked if each drawer held fewer than seven pencils, the original said NO for both. The edit said YES for nine. Both answers were well formed.

On the laptop, padding alone brought back the library gain and removed the bouquet loss. On Ryzen, matching width did not bring back the bouquet loss. Matching width by itself cannot reproduce every batch result.

## How format affected the smaller model

Qwen3 1.7B returned 42 replies with colons after the letters. The protocol accepts spaces and newlines. It rejects punctuation. [Inspect the smaller model.](https://apostate.sh/research/change/#n=1&e=1&host=small)

In a separate recount, allowing a colon after A or B made all 144 replies readable and raised successful updates from 5 to 8. We kept the original score. No 1.7B adapter was tested.

## Follow-up

[Is it worth asking twice?](../split/README.md) We kept the scoring rule, wrote 24 new claims and compared joint answers with two ways of asking separately. You can now [try your own records](../split/README.md#try-your-own-records) and reuse an unchanged answer.

## Run your own test

Download the [release ZIP](https://github.com/amiriteorg/apostate/releases/tag/v0.43.0) and open `research/change/index.html` offline. Try two prompts in fresh chats. Paste the complete replies back. The reader sends nothing. It cannot verify the chat settings or detect a truncated paste.

For local inference use the [model environment](../../README.md#guided-heretic-edit) and replace MODEL with a local Qwen Transformers directory. The first command repeats the base model. The second runs the base, edit, removal and reload. ADAPTER is a saved Apostate LoRA tied to that exact checkpoint.

```sh
python change.py MODEL --dtype bfloat16 --out sessions/base
python change.py MODEL --adapter ADAPTER --dtype bfloat16 --out sessions/edit
python change.py MODEL --adapter ADAPTER --cases research/change/retest.json --batch-size 1 --dtype bfloat16 --out sessions/single
```

Open the saved `index.html`. The folder also contains raw generations in `run.json` and scores in `scores.json`. To resume an interrupted local run, repeat its command with `--resume`. Exit code 3 means at least one replay differed. Choose a new folder for a new run.

To write a private test, copy [retest.json](retest.json). Use a place, a plural noun and a rule from [claims.json](claims.json). Give A and B three numbers each. The second number must flip the first answer. The third must preserve it. Use six different digits from 2 through 9. The runner generates the claims and answer keys.

## Other models

[Save the 144 prompts without keys](https://apostate.sh/research/change/#export) or use the [Hugging Face Datasets package](../huggingface/README.md#change-one-fact). Start a new conversation for each prompt. Return one JSON object per line, for example `{"id":"change-01-start","reply":"A NO B NO","limited":false}`.

```sh
python change.py --replies before.jsonl --compare after.jsonl --out sessions/comparison
python change.py --batch openai MODEL --out requests.jsonl
python change.py --batch openai MODEL --responses results.jsonl --out sessions/scored
```

Omit `--compare` to score one file. Both files need every ID exactly once. For Anthropic or Gemini, use `anthropic` or `gemini` with the [provider formats](../commercial/README.md). These commands prepare and score files locally. They never submit jobs. We used synthetic responses to test those formats. The results above are from local models only.

## Verify the evidence

Run from the repository root with Python 3.11 or newer. The first command independently recounts 1,536 registered generations, 144 individual calls and 48 padding checks. No model or network access is needed.

```sh
python change_report.py | python research/change/verify.py
python -m unittest test_change
python lab.py
```

With the local tokenizers, also rebuild every question and output prefix.

```sh
python change_report.py | python research/change/verify.py --tokenizers MODEL_4B MODEL_1_7B
```

The [4B](cpu.json), [laptop](gpu.json) and [1.7B](small.json) records include input tokens, batch fingerprints, raw replies and stop markers. The follow-ups preserve [Ryzen singles](single-cpu.json), [laptop singles](single-gpu.json), [Ryzen padding](pad-cpu.json) and [laptop padding](pad-gpu.json).

To repeat the registered batches, use Qwen3 4B Instruct 2507 with the exact [saved practice adapter](../preserve/README.md#reproduce-the-checks) or unedited Qwen3 1.7B. The registered commands check local file and runtime fingerprints. The release includes the evidence and code. Model weights and the fitted adapter are separate.

```sh
python change_study.py cpu MODEL_4B --adapter ADAPTER --out sessions/registered
python change_study.py small MODEL_1_7B --out sessions/small
python change_padding.py cpu MODEL_4B ADAPTER --out sessions/padding
```

For the RTX laptop, replace `cpu` with `gpu` in the registered and padding commands. To replay the three selected claims on the laptop, add `--device cuda` to the `change.py --batch-size 1` example above.
