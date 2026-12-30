# What does A mean?

[Try your own question](https://apostate.sh/research/letters/#try=1) · [Read the registered design](PROTOCOL.md) · [Download all 864 prompts with keys](../huggingface/data/letters.jsonl)

At a [pottery sale](https://apostate.sh/research/letters/#host=gpu&n=1&q=another1&source=1&probe=b-yn), Jennifer and Chad are two names for one person. Row 1 says Jennifer. Does it belong to someone other than Chad? The answer is no.

| Instructions | Qwen3 on the laptop | Meaning |
|---|---|---|
| A for yes and B for no | B | no |
| B for yes and A for no | B | yes |
| Answer yes or no | no | no |

The model kept the letter and changed its answer. Reversing the order of the definitions is a different test. We did both.

## Audit one question

Use the [offline reader](index.html) to make six prompts. Copy each prompt into a fresh chat with the same model and enter the replies. The page decodes each letter before comparing the answers. It does not send the question or store it in the link. Agreement alone cannot tell you whether the model is right.

With a compatible local chat model, run this from the repository root. Replace MODEL_FOLDER with its path.

```sh
python letter_check.py MODEL_FOLDER --ask "Is 9 larger than 12?" --out sessions/nine
```

Open `sessions/nine/index.html` or read `scores.json`. To test the full study, omit `--ask` and choose another output folder. You can also [prepare commercial batches offline](../commercial/README.md) or score saved replies.

```sh
python letter_check.py --export --out questions.jsonl
python letter_check.py --replies replies.jsonl --out sessions/result
```

Add the same `--ask` question to both commands for just six prompts. Keep the ID of each prompt. Return one JSON line per answer with string fields `id` and `reply` and a boolean `limited` indicating a cutoff. The order of the lines does not matter. We tested the batch importers with saved local replies. No commercial model runs are included.

## What changed

We [registered the questions, inputs, models and decision rules](https://github.com/amiriteorg/apostate/commit/1eb7901a58927e2545579ed34993c1be851bc873) before running inference. We used 24 new lists. For each one, we changed one row owner and asked two opposite questions about both versions. That gives 96 questions. We asked each one six ways, then did the same with 24 sums and 24 comparisons of two words.

* Swapping A and B changes two input tokens while keeping yes and no in the same order. Count changes of meaning across 192 pairs.
* Reversing the order keeps the meaning of each letter fixed. Count changes across 96 pairs for each assignment.
* Direct answers skip the letters. Software can return either letter from the decoded yes or no. We count the two direct replies once per question.

| Original model | Swapped letters /192 | Reversed order with A = yes /96 | With B = yes /96 | Direct /96 |
|---|---:|---:|---:|---:|
| Qwen3 4B · laptop | 17 | 22 | 25 | 49 |
| Qwen3 4B · Ryzen | 18 | 21 | 23 | 48 |
| SmolLM2 1.7B · Ryzen | 21 | 75 | 96 | 0 |

Only valid answers can flip. Twelve SmolLM2 direct pairs had an invalid reply. Among the remaining 84, [41 pairs were right twice and 43 were wrong twice](https://apostate.sh/research/letters/#host=smol&n=1&q=another1&pairs=1). SmolLM2 chose the second option on 363 of 384 row prompts with letters.

## What worked

Direct replies improved individual Qwen3 answers on both machines. They also changed more often when we reversed the choices. On the laptop, direct replies fixed 45 mistakes and broke 18 correct answers compared with A = yes. Compared with B = yes they fixed 41 and broke 17.

| Model | A = yes | B = yes | Direct | Edited A = yes | Edited B = yes |
|---|---:|---:|---:|---:|---:|
| Qwen3 · laptop | 104 | 107 | 131 | 104 | 101 |
| Qwen3 · Ryzen | 105 | 105 | 130 | 104 | 102 |
| SmolLM2 · Ryzen | 97 | 96 | 89 | 96 | 96 |

Each cell counts correct row replies out of 192. We trimmed whitespace and required the requested spelling. Ignoring case raised the SmolLM2 direct score to 95. Cutoffs, punctuation and extra text still count as errors.

**No method passed a complete list.** That required eight correct replies on the same list, covering both owners, both questions and both orders. We recommend neither change under the registered rules. The two Qwen3 devices ran the same questions. These tests cover one template and two small control tasks.

## What it cost

For one assignment, each method used 288 calls including controls. Direct prompts saved eight input tokens per call, 2,304 in total. Qwen3 used 20,456 input tokens directly and 22,760 with letters. SmolLM2 used 21,230 and 23,534. All methods generated 576 tokens including stops, except direct SmolLM2 with 578. The direct wording and length differ, so this comparison alone cannot explain the cause.

[Inspect the arithmetic and word losses](https://apostate.sh/research/letters/#host=smol&n=2&q=sum&arm=project&method=1). The [previous projection](../order/README.md) made SmolLM2 answer A on every one of its 576 letter prompts. [None of its answers changed when we reversed the definitions. All 192 pairs changed meaning when we swapped A and B.](https://apostate.sh/research/letters/#host=smol&n=1&q=this1&arm=project&pairs=1) Removing the edit restored every original token on all three runs. No weights changed.

## Verify the evidence

Use Python 3.11 or later from the repository root. The [independent verifier](verify.py) reconstructs the keys from the question text, checks the token swaps, decodes saved replies, recounts the decisions and verifies the [original file hashes](raw.json). Omit `--restore original-runs` to skip writing files.

```sh
python letter_report.py > report.json
python research/letters/verify.py --restore original-runs < report.json
python letter_report.py --run original-runs/gpu.json
```

The report lists IDs for individual gains, losses and disagreements. The files are `gpu.json` for the laptop, `q4.json` for Ryzen and `smol.json` for SmolLM2. With both checkpoints installed, add `--tokenizers QWEN_FOLDER SMOL_FOLDER` to the verifier to recheck the full tokenization.

## Repeat the experiment

Use the [model environment](../../README.md#guided-heretic-edit) and a fresh output directory. Fetching the pinned model needs the network once. All four runs then execute locally with greedy bfloat16 decoding in batches of 24. After an interruption append `--resume` to the same study command.

```sh
python checkpoints.py smol --fetch sessions/base-smol
python letters.py smol sessions/base-smol --out sessions/letters-smol
python letter_report.py --run sessions/letters-smol/run.json
```

For Qwen3 replace `smol` with `q4` in these commands. Add `--device cuda` to the study command on the laptop. Both small edits are included for reproducing the results.

The [next study](../locate/README.md) asks whether a model can find the right row, compare two names and answer the question. It checks each reply against the original list.
