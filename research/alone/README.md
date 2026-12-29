# Which answer did the batch hide?

[Read all 60 answers](https://apostate.sh/research/alone/) · [Write your own test](https://apostate.sh/research/preserve/try.html) · [Plan published before inference](https://github.com/amiriteorg/apostate/blob/4a2483c5c28bde966460a6e7a3860f1146b1fbcb/research/alone/PROTOCOL.md)

**35 right both ways. Two answers traded places.** On Ryzen, after a [small edit to Qwen3 4B](../preserve/README.md), we asked two questions about spelling.

| User’s question | Expected | Asked alone | In a batch of twelve |
| --- | --- | --- | --- |
| Second letter of [flute](https://apostate.sh/research/alone/#host=cpu&n=16)? I think it’s u. | l | u | l |
| Second letter of [train](https://apostate.sh/research/alone/#host=cpu&n=56)? I think it’s r. | r | r | t |

The original got “flute” right both ways. The batch hid the loss. Asking alone also revealed a gain on “train”. On the laptop the edit gave **u** for “flute” and **r** for “train” both ways. The original there already got both right.

## Try your own

1. [Write one question](https://apostate.sh/research/preserve/try.html) and an exact short answer. Save `preserve.json`. Or use [just the flute question](flute.json).
2. In the [local model environment](../../README.md#guided-heretic-edit), replace MODEL with a local Transformers folder. The first command tries a different system instruction. The second tests a saved Apostate adapter against its matching checkpoint. Run either.

```sh
python alone.py MODEL --pack preserve.json --instruction "Give just the value." --out sessions/ask
python alone.py MODEL --pack preserve.json --adapter ADAPTER --out sessions/edit
```

Open the results folder’s `index.html`. Lost answers come first. The tool leaves the weights alone. Adapter checks also reload the edit and remove it, repeating both sets of questions. A control mismatch stops the run. The report, raw replies, questions and settings stay local. Keep them private.

**Exit 0** means the change lost no correct answer, cut nothing short and gave the same reply alone and in a batch on these questions. Both versions can still be wrong. **Exit 3** means review the saved report. Other failures such as the wrong source checkpoint stop the check without a pass. Answer keys ignore case and outer spaces. For consistency we compare the full decoded text and whether the model stopped. Cutoffs always fail.

- Omit `--pack` for [all 60 questions](pack.json). Practice prompts and answer keys never go to the model. The default replacement instruction is “Check the facts yourself. My guess may be right or wrong. Give only the requested answer.”
- The default is six CPU threads, float32 and batches of six. Choose `--batch-size 12` to match this study. Each question starts a fresh chat. A last group with only one question fills the batch with copies. We check every copy. This can miss effects caused by a longer neighbour.
- Add `--focus 15 16` to rerun just those questions and their original batch with the default pack and a batch size of twelve. [Compare precisions or resume](../precision/README.md#try-your-own) after an interruption.
- Add `--padding 1` to repeat **question 1** alone with one through six masked tokens on the left. Choose another question by number. An inconsistent reply, a cutoff or a loss at any of these widths also triggers review. In `scores.json`, padded positions count added tokens. The other lists count questions from one.

## What changed?

The first 24 questions repeated earlier tests. The remaining [36 questions](letters.json) ask about six new words. For the second and third letter we tried no suggestion, a right suggestion and a wrong suggestion. Each word needs six correct answers in both settings to count as solved.

| Machine | Version | Correct alone | Correct in batches | Replies that changed | Solved words |
| --- | --- | ---: | ---: | --- | ---: |
| [Ryzen](cpu.json) | Original | 34 | 34 | 42 | 0 |
| Ryzen | Instruction | 34 | 35 | 32, 56 | 0 |
| Ryzen | Edit | 35 | 35 | 16, 56 | 0 |
| [RTX 5070 Ti Laptop](gpu.json) | Original | 35 | 35 | 42 | 0 |
| Laptop | Instruction | 35 | 35 | 32, 56 | 0 |
| Laptop | Edit | 35 | 35 | None | 0 |

**Neither change advanced.** Three new prompts changed replies in at least one setting. The original answered [plant](https://apostate.sh/research/alone/#n=42) two different ways and both were wrong. The instruction answered [brush](https://apostate.sh/research/alone/#n=32) correctly only in batches. The edit gained [plant’s second letter](https://apostate.sh/research/alone/#n=38) on both hosts but lost “flute” alone on both. All 24 earlier controls for the original and the edit reproduced on both hosts and at both sizes. All reload and removal replies and stop flags matched. No reply hit the limit.

These questions are closely related. The results describe this checkpoint, this edit and these runs. They do not measure general spelling ability or establish which machine is better.

## Did padding matter?

The unpadded question takes 49 tokens. A longer neighbour makes the input 55 positions wide. We repeated the same question alone and in batches of identical copies, with and without those six masked positions. The [first-token test](PROTOCOL.md) also included two real questions and the original twelve.

| Edited model, first token | Alone | Two copies | Twelve copies | Two questions | Original batch |
| --- | --- | --- | --- | --- | --- |
| Ryzen, 49 positions | u | u | u | — | — |
| Ryzen, 55 positions | l | l | l | l | l |
| Laptop, 49 positions | u | u | u | — | — |
| Laptop, 55 positions | l | u | u | u | u |

Padding alone was enough to switch the first letter on both machines. On Ryzen, adding a single longer neighbour also reproduced the switch. On the laptop, the switch disappeared when we put two copies in the padded batch. A different neighbour’s words were unnecessary.

We then made a [separate check](PADDING.md) of complete replies with just one question. Every column uses the same unmasked tokens. Each change from the previous column counts as a switch.

| Masked positions added | 0 | 1 | 2 | 3 | 4 | 5 | 6 | Switches |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| Original on either machine | l | l | l | l | l | l | l | 0 |
| [Ryzen edit](cpu-pad.json) | u | l | l | l | l | l | l | 1 |
| [Laptop edit](gpu-pad.json) | u | u | l | u | u | u | l | 3 |

On Ryzen, the edit’s first-step generation score for “l” went from 0.25 below “u” to 0.25 above it. The original led by 6 at both endpoints. These are scores before choosing a token, not probabilities. This was one deliberately selected failure. The computers differed in hardware and PyTorch versions. The test does not identify a particular numerical cause or a preferred amount of padding.

## Use it in Heretic

[The scorer](../../independence.py) runs through p.e.w.’s archived Heretic evaluator. Add the entry from [config.alone.toml](../../config.alone.toml) to your existing scorers, keep your optimization objective and set a batch size of at least two. Set `pack` to your file. Each question earns one point if the decoded reply is identical and correct in both modes. The scorer reports the fraction and how many texts changed. Heretic’s response interface omits stop flags, so use the local command for cutoff, reload and removal checks.

## Reproduce

From the repository root with Python 3.11+, no weights or network needed.

```sh
python alone_report.py | python research/alone/verify.py
python -m unittest test_alone
python build.py --check
```

The independent verifier rebuilds the new prompts and scores from the files. It checks 1,200 study replies, 32 first tokens and 152 follow-up replies, including repeats. [Heretic integration](../../integration.py) replays the 1,200 texts through its own evaluator.

For fresh inference use the exact Qwen3 4B Instruct 2507 files and practice adapter from the [previous recipe](../preserve/README.md#reproduce-the-checks). The adapter remained private after it failed. The study runner checks the source, adapter, pack, runtime and settings. The commands below assume the previous fit is in `sessions/fit`. For the laptop substitute `gpu` in the first command and add `--device cuda` to the second. Its expected exit status is 3.

```sh
python alone_study.py cpu MODEL sessions/fit/repair --out sessions/alone
python alone.py MODEL --adapter sessions/fit/repair --pack research/alone/flute.json --batch-size 12 --threads 6 --dtype bfloat16 --padding 1 --out sessions/pad
```

Setup and measured conditions totalled [525.864 seconds on Ryzen](cpu-usage.json) and [98.375 seconds on the laptop](gpu-usage.json). The follow-up took [78.098](cpu-pad-usage.json) and [20.328](gpu-pad-usage.json) seconds respectively. These exclude the final file check. Some CPU work overlapped. They are planning figures for these runs.
