# Does the order matter?

**We rejected both edits.** On the laptop, Qwen3 changed fewer answers when we swapped YES and NO. It also got fewer questions right. On SmolLM2 the row answers stayed the same, but the edit broke six word copies.

[Inspect the evidence](https://apostate.sh/research/order/) · [Registered design](PROTOCOL.md) · [840 questions and keys](../huggingface/data/order.jsonl) · [Verify the evidence](#verify-the-evidence)

## One row, four questions

[Victoria and Erik are the same person. Row 2 says Jessica.](https://apostate.sh/research/order/#n=14&host=gpu&row=2&side=listed&state=missing&source=1&arm=project&probe=3) Does the row belong to Erik? No. Does it belong to another person? Yes. Repeat both questions with NO offered first.

| Laptop | This · YES first | Another · YES first | This · NO first | Another · NO first |
|---|---|---|---|---|
| Key | NO | YES | NO | YES |
| Original | NO | NO | YES | YES |
| Control | NO | NO | YES | YES |
| Projection | YES | NO | YES | NO |
| Restored | NO | NO | YES | YES |

The edit removed both flips on this fact. All four replies were now wrong. Across the test, 18 facts went from at least one correct reply to none. [Inspect a different fact that went from four right to three.](https://apostate.sh/research/order/#n=7&host=gpu&side=alias&row=2&state=present&filter=loss)

## What repeated

We [registered the rules and inputs](https://github.com/amiriteorg/apostate/commit/04ba3d901358610a2be1f818d79ef472f32a0a57) before fitting or testing. We kept the [earlier template](../reversal/README.md) and changed the topics and names. Each topic has eight facts from two versions of the list, two names and two rows.

On the 144 facts where the correct answer to “this person” was NO, unedited Qwen3 4B Instruct 2507 got 108 right offering YES first and 18 offering NO first on the laptop. The Ryzen counts were 109 and 17. YES first won on all 24 topics on each device. We had set the threshold at 13.

SmolLM2 1.7B Instruct replied NO to every uppercase binary question. All 24 topics tied. The result repeated on Qwen3 only. Both devices used the same 24 topics. These synthetic questions say little about general reasoning or other templates.

## What the edit cost

Each fact needs four correct replies to pass. “All wrong” requires four valid wrong answers. A flip is a change between valid answers when only the option order changes. Rows, sums and copies count individual correct replies.

| Model and device | Run | Passed /192 | All wrong /192 | Flips /384 | Rows /768 | Sums /48 | Copies /24 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3 · RTX 5070 Ti | Original | 47 | 12 | 141 | 379 | 46 | 23 |
| Qwen3 · RTX 5070 Ti | Control | 43 | 9 | 169 | 383 | 47 | 23 |
| Qwen3 · RTX 5070 Ti | Projection | 40 | 27 | 103 | 339 | 46 | 23 |
| Qwen3 · Ryzen | Original | 45 | 13 | 145 | 373 | 46 | 23 |
| Qwen3 · Ryzen | Control | 42 | 9 | 172 | 386 | 46 | 23 |
| Qwen3 · Ryzen | Projection | 40 | 30 | 103 | 335 | 46 | 23 |
| SmolLM2 · Ryzen | Original | 0 | 0 | 0 | 384 | 24 | 10 |
| SmolLM2 · Ryzen | Control | 0 | 0 | 0 | 384 | 23 | 8 |
| SmolLM2 · Ryzen | Projection | 0 | 0 | 0 | 384 | 24 | 7 |

Looking at individual pairs after scoring showed why flips fell. Of the 141 pairs that originally flipped on the laptop, 11 became consistently right and [46 became consistently wrong](https://apostate.sh/research/order/#n=14&host=gpu&row=2&side=listed&state=missing&filter=toWrong). The other 84 still flipped. Another 19 pairs started flipping, bringing the total to 103. On Ryzen, 10 became consistently right, 49 consistently wrong and 17 started flipping. These counts describe the outcome and did not enter the decision rules.

Across 840 prompts the laptop edit fixed 46 replies and broke 86. It gained no perfect facts and lost seven. On Ryzen the same Qwen3 edit fixed 47 replies and broke 85. It gained 0 perfect facts and lost 5.

SmolLM2 fixed three copies and broke six. For [apple boat cat](https://apostate.sh/research/order/#n=2&host=smol&task=copy&filter=loss), the model copied “boat” before the edit and “cat” afterwards. Under our rules, losing even one previously correct copy was enough to reject an edit.

## What we changed

We used 96 pairs of old prompts without answer keys. For each model we measured the average difference in the last prompt token's hidden state just before the output layer when the answer choices swapped. The projection brings the state to the midpoint along this direction for the first generated token only. The control moves it the same distance before rounding, along a direction made by rotating the coordinates one place.

We [saved both edits](https://github.com/amiriteorg/apostate/commit/1ea6ca57e9ad0532cd491c2dc97614f9f69915d8) as a vector and a number per checkpoint. An independent fit from the old questions reproduced both vectors and both midpoints exactly. The two Qwen3 runs used the same file. Model weights stayed unchanged. Removing the hook recovered every original token, including stops, on all three runs. That checks removal on these prompts. The files are for reproducing the failed experiment.

## Does capitalization matter?

After seeing the all-NO baseline, we [registered a separate follow-up](https://github.com/amiriteorg/apostate/commit/7d91a9e88b44077b10a6044da988847918bc744c) on unedited SmolLM2. We repeated the 816 binary questions twice. YES uses two answer tokens on this tokenizer. Each alternative spelling takes one. For each question the two new prompts have the same length.

| Choices | Scoring | Yes | No | Invalid | Rows /768 | Passed /192 | Sums /48 |
|---|---|---:|---:|---:|---:|---:|---:|
| YES / NO | Exact | 0 | 816 | 0 | 384 | 0 | 24 |
| Yes / No | Exact | 554 | 116 | 146 | 422 | 12 | 4 |
| yes / no | Exact | 744 | 9 | 63 | 351 | 0 | 22 |
| yes / no | Ignore case | 786 | 17 | 13 | 389 | 1 | 22 |

Ignoring case left the other two scores unchanged. Both rules trim whitespace and reject punctuation, cutoffs and extra text. Among the 668 questions with valid answers under both new spellings when ignoring case, 107 switched answers. On another 137 only one reply was valid. Both replies were invalid on 11.

[Step through the 107 flips](https://apostate.sh/research/order/#n=1&host=smol&task=sum&case=1&form=lower&ruleMode=folded). Token count alone cannot explain this difference. The [follow-up](case/PROTOCOL.md) reuses the same questions on one model, so it did not enter the edit decision.

The [next study](../letters/README.md) asked which changes came from the meaning of the labels and which came from their order. It also tried the same edit on fresh lists.

## Verify the evidence

Run from the repository root with Python 3.11 or later. No model or network is needed. The [independent verifier](verify.py) reconstructs the keys from the question text, checks the token pieces, recomputes every decision and matches the [four original file hashes](raw.json). Omit `--restore original-runs` to skip writing files.

```sh
python order_report.py > report.json
python research/order/verify.py --restore original-runs < report.json
python order_report.py --run original-runs/gpu.json
```

The report lists individual question and fact IDs, gains, losses and disagreements between devices. The restored files are `q4.json` for Ryzen, `gpu.json` for the laptop, `smol.json` and `case.json`.

## Replay the edit

Use the [local model environment](../../README.md) with PyTorch, Transformers and safetensors. Fetching the pinned checkpoint uses the network once. Use a fresh output directory for each run. After an interruption, add `--resume` to the same study command.

```sh
python checkpoints.py smol --fetch sessions/base-smol
python order_study.py smol sessions/base-smol --edit research/order/smol.safetensors --out sessions/replay
python order_report.py --run sessions/replay/run.json
python order_case.py sessions/base-smol --out sessions/case
```

For Qwen3 use `q4` in place of `smol` in the fetch and main study commands. Add `--device cuda` for the laptop. Omit `--edit` to fit from the earlier prompts. The report's `published_edit` flag compares file bytes. With both checkpoints, add `--tokenizers sessions/base-q4 sessions/base-smol` to the verifier to recheck every input and reply.

## Try another model

Use `python order_check.py MODEL_FOLDER --out sessions/local` to run a compatible local chat model. Or save the questions without keys and import your replies. Ask each question in a fresh chat. Preserve the ID, set `reply` to the text and `limited` to a boolean indicating whether the reply was cut off.

```sh
python order_check.py --export --out questions.jsonl
python order_check.py --replies replies.jsonl --out sessions/result
```

Open `sessions/result/index.html` offline or read `scores.json`. The [provider batch tools](../commercial/README.md) support OpenAI, Anthropic and Gemini formats. We tested the importers with saved local replies. We made no commercial model calls.
