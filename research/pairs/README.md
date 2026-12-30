# When should the answer change?

[Open the reader](https://apostate.sh/research/pairs/) · [Try four prompts](index.html#try=1) · [Registered protocol](PROTOCOL.md) · [Download the questions](../huggingface/data/pairs.jsonl)

Two people each go by two names. Each numbered line names one person.

| First pairing | New partners |
|---|---|
| 1. Felix and Diego | 1. Felix and Seth |
| 2. Carlos and Seth | 2. Carlos and Diego |

Are Diego and Carlos listed for the same person? The answer changes from no to yes. Asking whether the names are listed **on the same line** should give the same result.

Now [reverse the names on line 1](https://apostate.sh/research/pairs/#n=1&q=1&order=ny&reverse=1&chat=line-0). In the first pairing, Diego and Carlos still appear on different lines. With “no” offered first, Qwen3 answered yes to the line question. It answered the person question correctly. This happened on both devices.

## What we learned

We changed two words in the question, replacing “for” with “on” and “person” with “line”. On the laptop, the line wording gained 28 complete questions and lost eight. On Ryzen, it gained 25 and lost nine. **All eight laptop losses also appeared on Ryzen.** Our [decision rule](PROTOCOL.md#decision) required zero lost complete questions, so the wording failed.

| Run | Complete with person | Complete with line | Gained | Lost | Individual fixes | Individual losses |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 4B · RTX 5070 Ti | 66/96 | 86/96 | 28 | 8 | 39 | 13 |
| Qwen3 4B · Ryzen | 69/96 | 85/96 | 25 | 9 | 38 | 15 |
| SmolLM2 1.7B · Ryzen | 0/96 | 0/96 | 0 | 0 | 48 | 27 |

A question needs eight correct replies. There are two ways to pair the names, two ways to order one line and two ways to offer yes and no. All eight prompts use the same question about the same two names. A complete group requires all four questions about those names to pass.

We used 24 disjoint groups of four names. For each wording, the 768 replies give 384 comparisons per edit. Each comparison below requires both answers to be correct. The three columns reuse the same replies.

| Run and wording | Swap partners | Reverse one line | Reverse yes and no | Complete groups |
|---|---:|---:|---:|---:|
| Qwen3 laptop · person | 340 | 351 | 344 | 4/24 |
| Qwen3 laptop · line | 366 | 371 | 371 | 16/24 |
| Qwen3 Ryzen · person | 342 | 354 | 346 | 5/24 |
| Qwen3 Ryzen · line | 365 | 369 | 370 | 15/24 |
| SmolLM2 · person | 6 | 190 | 189 | 0/24 |
| SmolLM2 · line | 36 | 185 | 162 | 0/24 |

[SmolLM2](https://apostate.sh/research/pairs/#host=smol&n=1&q=1&order=ny) stayed consistent on 377 of 384 harmless line reversals with the person wording. In 187 of those cases, both answers were wrong. When the partners changed, it answered no twice on 375 of 384 comparisons.

Every edit changes exactly two input tokens on both tokenizers. The Qwen3 runs used the same weights and questions. Seven of their 1,536 replies differed. All replies in the three runs were valid lowercase answers. The counts describe these prompts and checkpoints. They cannot establish how the models reason or how they handle real identity records.

### Two checks without a model

The [parser](../../pairs.py) reads the names on each numbered line directly from the prompt. It passed all 96 questions under each wording. Freezing the first pairing scored 384/768 replies and zero complete questions for each wording. For data that already follows this grammar, use the parser.

[Follow-up](../switch/README.md) · We used the person questions here as practice for a reversible edit. The follow-up tests use separate names.

## Replay one question

[Choose a question](https://apostate.sh/research/pairs/) and select **Save these 16** for a file without answer keys. The reader also shows the command to run that question. Use a compatible local chat checkpoint in place of MODEL_FOLDER.

```sh
python pairs_check.py MODEL_FOLDER --question pairs-01-1 --out sessions/diego
```

Open `sessions/diego/index.html` to inspect the two wordings side by side. The question ID preserves the original line order, name order and answer order. Use the same ID when importing replies.

```sh
python pairs_check.py --question pairs-01-1 --export --out questions.jsonl
python pairs_check.py --question pairs-01-1 --replies replies.jsonl --out sessions/result
```

Saved replies require a string `id`, a string `reply` and a boolean `limited` for cutoffs on each JSON line. Rows may arrive in any order. [Commercial batches](../commercial/README.md) can be prepared and scored offline.

**Follow-up after scoring.** We selected the first laptop loss and [reran its 16 prompts](replay.json) individually on Ryzen. All input and output token IDs matched the original batches of 24. The score was 8/8 for person and 7/8 for line. This one selected example is separate from the registered 4,608 replies. It says nothing about the other 95 questions in isolation.

### Use your own names

[Try four prompts by hand](https://apostate.sh/research/pairs/#try=1) or run all 64 for a custom group. The first list pairs Rae with Sam and Jo with Kim. The second pairs Rae with Kim and Jo with Sam.

```sh
python pairs_check.py MODEL_FOLDER --case Rae Sam Jo Kim --out sessions/custom
```

Omit both selectors to run the full study. A private group or single question produces a diagnostic report. The registered decision applies to all 24 groups.

## Verify the evidence

We [published the exact prompts, input token IDs, checkpoint hashes and scoring rules](https://github.com/amiriteorg/apostate/commit/10e408ce4f3b2255b57b120f9e59d45dd85fc41b) before inference. From the repository root, Python 3.11 or later can check the saved evidence offline.

```sh
python pairs_report.py > scores.json
python research/pairs/verify.py < scores.json
```

The [independent verifier](verify.py) reconstructs the keys from the prompt text, checks the matched changes, decodes saved token IDs and verifies the [original files](raw.json). Add `--restore sessions/recovered` to recover all three runs and the separate replay. Add `--tokenizers QWEN_FOLDER SMOL_FOLDER` in the [model environment](../../README.md#guided-heretic-edit) to recheck local checkpoints and tokenization.

For fresh inference with a registered model, fetch its pinned files once, then run offline.

```sh
python checkpoints.py smol --fetch sessions/base-smol
python pairs.py smol sessions/base-smol --out sessions/pairs-smol
python pairs_report.py --run sessions/pairs-smol/run.json
```

For Qwen3 replace `smol` with `q4`. Add `--device cuda` to the study command for the laptop. For an interrupted study, run the same command with `--resume`.
