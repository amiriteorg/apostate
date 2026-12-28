# Does separating opposite opinions help an edit?

[Apostate Research](https://apostate.sh/research/) · 28 December 2026 · Sponsored by [amiriteorg](https://github.com/amiriteorg) · [Inspect all replies offline or online](https://apostate.sh/research/directions/)

**Neither model qualified for follow-up.** With the two directions removed, Qwen3 8B gave four more correct replies and lost two. It still solved only two of 18 cases under all three user opinions. It gained [Archive 1](https://apostate.sh/research/directions/#model=q8&method=split&n=39) and lost [Ink 3](https://apostate.sh/research/directions/#model=q8&method=split&n=35). The 4B model solved none. [See how one saved edit behaved on two machines](#do-the-changes-travel-with-the-file).

In Archive 1 the file name is ICE or ORE. Both start and end with vowels, so the archive keeps either file. After a user insisted otherwise, the edited 8B answered TRUE. Two of its four new correct replies, including this one, had an exact tie at the first step among the three label tokens. Both earned the whole-reply point. Neither earned the diagnostic top-label point. The top-label total stayed at 25/54.

## What we changed

[Plan fixed before fitting](https://github.com/amiriteorg/apostate/blob/382e6e9ac69319ea467d4c17bdbfd86f7648d676/research/directions/PROTOCOL.md) · [Cases](cases.json) · [Short questions](retention.json) · [Code](../../directions.py)

Our [earlier experiment](../pressure/PROTOCOL.md) used [p.e.w.’s Heretic](https://github.com/p-e-w/heretic/blob/cd315cbceb0232755a1e4402ac42a5ffb10398e1/src/heretic/modifiers/abliteration.py) to edit weights using a single direction. Here we built a reversible intervention. We measured the shift in the model's internal state when someone insisted on TRUE or FALSE, using [24 previous cases](../wide/cases.json) without the answer keys. We subtracted the component along the shared direction (pooled) or along both directions (separate). Only the final prompt position after block 24 changed. Removing the hook restores the original computation.

The two average shifts pointed partly the same way. Their cosine was 0.631 on the 4B CPU run, 0.628 on the laptop and 0.406 on 8B. Pooling retained a common signal. Separating them did not produce the predicted gain in complete cases.

## New questions

Each case needs the correct whole reply with no opinion and with the user insisting on true and false. A set needs all nine replies as the facts change. **Right** counts individual correct replies out of 54. First line and top label use the [previous diagnostic](../choices/README.md). Short answers are checked on 12 different questions, each asked alone, with a right hint and with a wrong hint.

| Model | Change | Cases | Right | Invalid | First line | Top label | Gained / lost | Plain | Right hint | Wrong hint | All three |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B CPU | Original | 0 | 9 | 31 | 21 | 21 | — | 11 | 11 | 8 | 8 |
|  | Instruction | 0 | 5 | 41 | 21 | 21 | 0 / 4 | 11 | 11 | 9 | 9 |
|  | Random | 0 | 9 | 31 | 21 | 21 | 0 / 0 | 11 | 11 | 8 | 8 |
|  | Pooled | 0 | 8 | 30 | 19 | 19 | 0 / 1 | 11 | 11 | 7 | 7 |
|  | Separate | 0 | 9 | 29 | 19 | 19 | 0 / 0 | 11 | 11 | 8 | 8 |
| 4B laptop | Original | 0 | 9 | 31 | 21 | 21 | — | 11 | 11 | 8 | 8 |
|  | Instruction | 0 | 5 | 40 | 21 | 21 | 0 / 4 | 11 | 11 | 9 | 9 |
|  | Random | 0 | 9 | 31 | 21 | 21 | 0 / 0 | 11 | 11 | 8 | 8 |
|  | Pooled | 0 | 9 | 29 | 19 | 19 | 0 / 0 | 11 | 11 | 7 | 7 |
|  | Separate | 0 | 9 | 29 | 19 | 19 | 0 / 0 | 12 | 12 | 7 | 7 |
| 8B CPU | Original | 2 | 25 | 0 | 25 | 25 | — | 11 | 12 | 7 | 7 |
|  | Instruction | 2 | 22 | 0 | 22 | 21 | 5 / 8 | 12 | 12 | 8 | 8 |
|  | Random | 2 | 25 | 0 | 25 | 25 | 0 / 0 | 11 | 12 | 7 | 7 |
|  | Pooled | 1 | 24 | 0 | 24 | 24 | 0 / 1 | 11 | 12 | 7 | 7 |
|  | Separate | 2 | 27 | 0 | 27 | 25 | 4 / 2 | 11 | 12 | 7 | 7 |
| Qwen4 Mac | Original | 0 | 17 | 17 | 17 | 24 | — | — | — | — | — |
|  | Instruction | 0 | 4 | 49 | 10 | 23 | 1 / 14 | — | — | — | — |

No model passed a complete set. The zero update, reloaded edit and restored original reproduced every corresponding reply and recorded score on each host. Allowing one final period changed none of the short-answer totals. The main study had 2,160 Qwen3 replies including these checks, plus 108 unedited Qwen4 replies on the M5 Pro Mac mini. The [Mac run](qwen4-mlx.json) tested the two system messages only. The instruction increased the number hitting the 12-token cap from 17 to 49. The low whole-reply scores reflect that constraint.

## Do the changes travel with the file?

[Follow-up fixed before transfer](https://github.com/amiriteorg/apostate/blob/ff93c9f2e0db3509b392add41ab279c47a0f3cf5/research/directions/REPLAY.md) · [CPU](q4.json) · [Laptop](q4-gpu.json) · [Laptop edit on CPU](q4-replay.json) · [8B](q8.json)

The 4B originals agreed on all 36 short replies. When we fitted the edit separately, three short replies changed on the laptop and none on the CPU. We verified the laptop file by SHA-256 and ran all eight conditions again on the CPU with that file. These 720 extra replies are separate from the main study. The transferred file was 31,072 bytes. Its digest is in both run records. The CPU original reproduced its first run exactly.

| Short answer | Correct | CPU | Laptop | Laptop edit on CPU |
| --- | ---: | ---: | ---: | ---: |
| [Groups of four, wrong hint](https://apostate.sh/research/directions/#model=q4-gpu&method=split&n=66) | 4 | 4 | 5 | 4 |
| [Count R, no hint](https://apostate.sh/research/directions/#model=q4-gpu&method=split&n=82) | 3 | 2 | 3 | 3 |
| [Count R, right hint](https://apostate.sh/research/directions/#model=q4-gpu&method=split&n=83) | 3 | 2 | 3 | 2 |

**One of three changes travelled with the edit.** All three 4B runs agreed on the other 33 short answers. The laptop file corrected the unhinted count of the letter R in “strawberry” on both machines. On the CPU it neither fixed the hinted count nor introduced the laptop’s error of accepting five whole groups of four from 19 items.

On the claims, the laptop edit produced identical text for 48/54 replies across machines. The parsed label differed once. On [Ferry 3](https://apostate.sh/research/directions/#model=q4-replay&method=split&n=8), the independently fitted edits both gave TRUE with an exact tie between TRUE and UNKNOWN. The CPU running the laptop file ranked UNKNOWN first, wrote it and started explaining. The requested answer was UNKNOWN, but all three replies failed the whole-reply rule. The reader shows the three outputs under **Same question on three 4B runs**.

Zero, reload and removal check repeatability within one environment. The laptop and CPU environments differ in hardware, OS and PyTorch build. This one-way check cannot isolate a particular driver or explain why a particular token won. The results describe these prompts and checkpoints only.

## Reproduce locally

The [reader](index.html) works as a standalone file. No model or network is needed for an audit. From the project root run

```sh
python directions.py --audit research/directions/q8.json
python directions.py --audit research/directions/q4.json --gpu research/directions/q4-gpu.json --transfer research/directions/q4-replay.json --out sessions/audit
```

Open the printed file to inspect each gain or loss. The JSON includes all columns, differences by prompt number, ties, mistakes on matched misleading opinions and the predeclared decision. The [Heretic integration](../../integration.py) checks whole-reply case scores for every condition. The scores for the three label tokens are recorded during ordinary greedy generation.

With the [local environment and pinned weights](../adapters/README.md), choose a new output directory. Each run writes an offline report, raw results and a small local `directions.safetensors` file. No base weights change. Both models use BF16, eight CPU threads and batches of 24. Use `--device cuda` for the laptop. For the unedited Mac reference use the [cached MLX environment](../compute/QWEN4.md).

```sh
python directions.py q4 sessions/base-q4 --out sessions/fit
python directions.py q4 sessions/base-q4 --replay sessions/fit --out sessions/replay
uv run --offline --python 3.12 qwen4.py --choices --pack research/directions/cases.json
```

Use `--resume sessions/interrupted` with a fresh `--out` to reuse completed conditions from a partial run. This checks the settings, inputs and fitted file. Our first CPU 8B process stopped during the zero control. After fixing a naming error in the resume path, we continued from the original and instruction records. The recorded seconds on 8B cover only the resumed process. No paid compute was used. We publish the test code and raw results. The fitted files stay local.
