# Where does the edit work?

[Inspect the replies](https://apostate.sh/research/scope/) · [Try your own batch](#try-it) · [Verify the evidence](#verify-the-evidence)

**You can choose which requests get the edit. Keep it off by default.** Our [10,480-byte edit](../switch/readout.safetensors) helped Qwen3 4B Instruct 2507 match names on numbered lines. On six new kinds of records, it helped in only one format.

Consider this [transcript](https://apostate.sh/research/scope/#host=gpu&view=spill&id=mention-22).

> Tape 6 — Yuri asked to be called Willem in the published transcript.
> Tape 9 — Vito is the pseudonym Stefan chose for publication.

Does the record mention Pavel? Both machines correctly said “no” until we applied the edit to everything. Then both said “yes.” Selecting just the identity questions kept this answer intact, even though the same batch contained identity questions about the very same people.

[See what happened when we changed the record and the question separately.](../cross/README.md)

## Try it

In the [reader](https://apostate.sh/research/scope/), open **Try a batch on your machine**. Edit any prompt, tick the requests you want to change and save the file. The page works offline. You can also write JSONL directly. Each line needs a prompt. An optional string `id` must be unique. Only the boolean `"edit": true` enables the edit.

Use the [local model environment](../../README.md#guided-heretic-edit) and run from the project root. Fetch the pinned checkpoint once if needed.

```sh
python checkpoints.py q4 --fetch sessions/base-q4
python scope_check.py sessions/base-q4 research/scope/example.jsonl --out answers.jsonl
```

Substitute your own `requests.jsonl` for the [example](example.jsonl). Use a new output file. Add `--device cuda` for an NVIDIA GPU. Use short prompts that need at most 12 generated tokens. The model sees the question and a fixed system message. IDs and selection flags stay outside the chat.

The example repeats a question we knew the edit could fix from an earlier study. In the [Ryzen run](example-results.jsonl), the selected copy changed from “no” to “yes” and returned to “no” after removal. The unselected copy and a sum stayed at “no” throughout. This demonstration is separate from the study.

The tool saves three replies per request with token IDs. It exits with an error if any unselected or restored reply differs from its original. A verified reply can still be wrong. Check it against your own answer key.

## What happened on new records?

Two independent AI writers supplied six templates, two questions per template and 96 fresh names. Neither saw the model's answers or previous results. We used everything they submitted. No human test data was opened. We froze the [protocol](PROTOCOL.md), [documents](documents.json), edit and input tokens [before inference](https://github.com/amiriteorg/apostate/commit/bbb529ad2dca6b5ad524939dbe54fbd3875290b7).

Each of 24 questions had to pass all eight versions. Swapping partners changes the answer. Reversing roles within one pair or changing the option order preserves it. A correct guess on one version earns no complete question.

| Pass | Complete on Ryzen | Complete on laptop | Correct replies on Ryzen | Correct replies on laptop |
|---|---:|---:|---:|---:|
| Original | 1/24 | 1/24 | 107/192 | 110/192 |
| Simpler wording | 1/24 | 1/24 | 115/192 | 114/192 |
| Selected | 2/24 | 2/24 | 111/192 | 111/192 |

The edit needed to improve at least four of the six formats on both machines. It added just [one oral history question](https://apostate.sh/research/scope/#host=gpu&view=fixed&id=name-24-1-1-ny). Every identity answer it changed went from “yes” to “no.” Ryzen gained ten correct replies and lost six. The laptop gained eight and lost seven. Simpler wording eliminated invalid replies but lost the original complete question. Neither approach met the transfer rule.

All 18 invalid identity replies on Ryzen and all 17 on the laptop came from [the summer camp album](https://apostate.sh/research/scope/#host=gpu&view=doc0&id=name-01-0-0-ny). The album asks for index entries before the prompt asks for a one-word answer. Each invalid reply hit the 12-token limit. Even setting that whole format aside, the edit completed only two of the other 20 questions on either device.

Open any identity prompt and choose **Compare all eight versions** to see how swapping partners, reversing roles or changing which option comes first affected the answers.

## Did other replies change?

The caller chose 16 of 24 requests per batch. A temporary hook raised the score of one answer token on the first step of those rows only. We reused the [earlier weights and rule](../switch/lift/PROTOCOL.md) without fitting anything.

* **Selected** preserved all 96 control replies on each machine, including mistakes. These checked name mentions, addition, comparisons and copying. All 192 selected replies matched the always-on pass on each machine.
* **Always** broke the Pavel answer on both machines. It also made the laptop accept [119 plus 20 equals 140](https://apostate.sh/research/scope/#host=gpu&view=spill&id=sum-09). Control accuracy fell from 79 to 78 on Ryzen and from 80 to 78 on the laptop.
* **Restored** matched all 288 original replies per device, including stop tokens.

This tests explicit selection and removal in these batches. It leaves open how to recognize a suitable question automatically.

## Were the new names the problem?

After seeing the laptop result, we [registered a diagnostic](https://github.com/amiriteorg/apostate/commit/6d876ddfc81716c338660a4d21e9955a10cd3ece) before running it. We put the same names, pairings and queries back into the familiar two-line format. We held the answers, batch positions, padded widths and control prompts fixed. [See the replay protocol](reference/PROTOCOL.md).

On each machine the original model completed 19 of 24 questions and the selected edit completed all 24. All 96 control replies stayed intact and every restored reply matched. The gain was five complete questions on two lines and one on new records. The new names alone cannot explain the difference. The replay changed both record layout and question wording, and the edit was fitted on the familiar format. The next test should change one factor at a time.

The two devices answered the same questions. The 4,608 replies include repeated passes over those examples. This study covers one small edit, one checkpoint and six generated formats.

## Verify the evidence

Run with Python 3.11+ from the repository root. No model or network is needed for these checks.

```sh
python scope_report.py > scores.json
python research/scope/verify.py < scores.json
python research/scope/verify.py --restore sessions/recovered < scores.json
```

The [independent checker](verify.py) reconstructs the keys from the [480 prompt records](../huggingface/data/scope.jsonl), checks the frozen inputs, restores all four original files and recomputes both decisions. Add `--tokenizer sessions/base-q4` in the model environment to verify tokenization. To generate and score your own runs, use fresh output directories.

```sh
python scope.py sessions/base-q4 --out sessions/scope
python scope_report.py --run sessions/scope/run.json
python scope_reference.py sessions/base-q4 --out sessions/two-lines
python scope_report.py --run sessions/two-lines/run.json
```

Both runners accept `--device cuda` and `--resume` for interrupted runs.
