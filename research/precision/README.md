# Does float32 help?

[Read the replies](https://apostate.sh/research/precision/) · [Plan published before inference](https://github.com/amiriteorg/apostate/blob/2fc1ad4c2fdf2f542b336370b7cc027c1648988c/research/precision/PROTOCOL.md) · [Test pack](../alone/pack.json)

What’s the second letter of “flute”? The user suggested **u**. On Ryzen, our edited Qwen3 4B answered **u** alone and **l** in a batch. We changed just the inference precision. With float32 it gave **u** every time.

**Check correctness and consistency separately.** More consistent replies can mean losing the right answer. If you’re checking an edit, keep the questions you care about in their original batches and also ask them alone.

## Try your own

In the [local model environment](../../README.md#guided-heretic-edit), replace MODEL with a local Transformers directory. Run from the project root. This checks “flute” with and without a hint, before and after the replacement instruction. You can read the published replies without running a model.

```sh
python alone.py MODEL --batch-size 12 --focus 15 16 --compare-precision --out sessions/pair
```

Open `sessions/pair/index.html` offline. Read the flagged questions first. The tool records the reply, any cutoff and the number of masked positions. A single padded question uses the same input row and mask it had in its real batch. For this pair the model generates 16 replies per version and precision. That covers the 12 original rows plus two questions asked singly at two widths.

- **Use your questions.** [Write a short test](https://apostate.sh/research/preserve/try.html). Add `--pack preserve.json` and choose one or more test numbers starting at 1. Keep the pack order and batch size. Practice questions never enter the check. The results directory contains private prompts and answers.
- **Test a change.** Add `--instruction "Give just the value."` or `--adapter ADAPTER` for a matching Apostate edit. An adapter run also reloads the edit, then removes it and checks the original again.
- **Use less memory.** Omit `--compare-precision` and add `--dtype bfloat16` for one run. A comparison loads bfloat16 and then float32, one at a time. Float32 weights occupy twice as many bytes. Choose a device that can fit them.
- **Continue a stopped run.** Repeat the same command with `--resume`. Each completed batch has a checksum tied to the inputs, settings, version and row numbers. The tool reuses complete batches and reruns the interrupted one. Use a new folder for a different experiment.

Exit 3 means the change lost a correct answer, cut a reply short or gave different replies across the three settings. Precision comparisons also flag a change in either version between precisions. Exit 0 means these checks passed. Both versions can still be wrong. Only selected questions count. If a last batch has just one question the program fills it with copies and checks every copy.

### Use it in Heretic

Add the [Alone scorer](../../config.alone.toml) to an existing Heretic evaluation and set `focus = [15, 16]` under `[scorer.Alone]`. Keep `batch_size = 12`. The plugin compares text alone and in the original batch. The standalone command also checks padding, stop flags and precision. We replay the saved single and batched texts through [Heretic’s evaluator](../../integration.py).

## What happened

We picked four questions that had already changed in the [earlier run](../alone/README.md) and four matched questions without a hint. These eight examples cannot estimate a general error rate. The table counts a change when the full reply or cutoff flag differs between a question asked alone and in a batch. Each entry covers eight prompts. Reload and removal are controls and do not enter these totals.

| Qwen3 | Version | bfloat16 changes | float32 changes | Correct at bfloat16 | Correct at float32 |
| --- | --- | ---: | ---: | --- | --- |
| 4B | Original | [1 (42)](q4-bfloat16.json) | [0](q4-float32.json) | 4 / 4 / 4 | 4 / 4 / 4 |
| 4B | Instruction | [2 (32, 56)](q4-bfloat16.json) | [0](q4-float32.json) | 4 / 5 / 5 | 5 / 5 / 5 |
| 4B | Adapter | [2 (16, 56)](q4-bfloat16.json) | [0](q4-float32.json) | 4 / 4 / 4 | 3 / 3 / 3 |
| 8B | Original | [0](q8-bfloat16.json) | [0](q8-float32.json) | 5 / 5 / 5 | 5 / 5 / 5 |
| 8B | Instruction | [0](q8-bfloat16.json) | [0](q8-float32.json) | 5 / 5 / 5 | 4 / 4 / 4 |
| 14B | Original | [0](q14-bfloat16.json) | [0](q14-float32.json) | 5 / 5 / 5 | 5 / 5 / 5 |
| 14B | Instruction | [0](q14-bfloat16.json) | [0](q14-float32.json) | 5 / 5 / 5 | 5 / 5 / 5 |
| 4B laptop | Original | [1 (42)](q4-gpu.json) | — | 5 / 5 / 5 | — |
| 4B laptop | Instruction | [2 (32, 56)](q4-gpu.json) | — | 5 / 5 / 5 | — |
| 4B laptop | Adapter | [0](q4-gpu.json) | — | 4 / 5 / 4 | — |

Parentheses give the question numbers. Correct counts run in order **alone / padded / batch**. Ryzen ran both precisions. The laptop ran bfloat16 only.

On Ryzen the number of switches fell from **5 to 0** across 56 prompt and version combinations per precision. All five came from 4B. None recurred on 8B or 14B, including under the same instruction. We found two disagreements between the padded row and its batch across 136 comparisons, both on the laptop. These are repeated measurements of eight questions.

**Float32 failed the rule we set in advance.** It lost six correct replies across three questions and gained one. On 8B, the instruction lost [“brush” without the hint](https://apostate.sh/research/precision/#n=31&mode=instruction) (31) in all three settings.

The [4B adapter](../preserve/README.md#what-changed-on-qwen3-4b) lost two distinct correct answers on Ryzen when we switched to float32. “Flute” (16) was lost both padded and in the batch. “Train” (56) was lost alone. The replacement instruction gained “brush” (32) alone. The original switched between two wrong answers to “plant” (42) at bfloat16. Fixing that disagreement did nothing for correctness.

**Keep the batch.** On the laptop the padded single question disagreed with the real batch twice. The original gave **p** padded and **l** batched for [plant](https://apostate.sh/research/precision/#n=42&mode=original), both wrong. The edit gave **l** padded and **u** batched for [flute](https://apostate.sh/research/precision/#n=16&mode=adapter). A test that used only the padded row would have credited the edit with a correct answer. The CPU and GPU also used different PyTorch builds. We cannot assign the difference to hardware alone.

[Can we still run a batch just once?](../mixed/README.md) We kept all twelve questions in place and switched off the adapter on selected rows.

## Verify without weights

```sh
python precision_report.py | python research/precision/verify.py
python -m unittest test_precision
python build.py --check
```

[The independent check](verify.py) uses the Python standard library. It rebuilds the keys from the words, checks model and prompt fingerprints against the pinned files and previous records, and recounts the switches, gains and losses. The report lists each question number. Correctness ignores case and outer whitespace. A cutoff always fails. The raw records include 48 original batch rows and eight questions at each single width per condition. Across 23 conditions that gives 1,472 saved replies. Every one of the 560 repeated 4B bfloat16 replies and its stop flag matched the previous run. Reload and removal reproduced the edited and original replies respectively.

## Repeat inference

Use the [pinned checkpoints](../../checkpoints.json) and the [earlier adapter recipe](../preserve/README.md#reproduce-the-checks). The study command checks the exact files and runtime. The 4B adapter remained private after failing the earlier test. It only fits 4B. Use the personal command above to try another adapter or to run 4B without one.

```sh
python precision.py q4 MODEL4 --adapter sessions/fit/repair --dtype bfloat16 --out sessions/q4-bfloat16
python precision.py q8 MODEL8 --dtype bfloat16 --out sessions/q8-bfloat16
python precision.py q14 MODEL14 --dtype bfloat16 --out sessions/q14-bfloat16
```

Repeat with `float32` in the option and folder name. The separate laptop control used the first command with `--device cuda`. We used six CPU threads, greedy decoding, up to 24 new tokens and groups of twelve. Qwen3 4B Instruct 2507 uses its default template. Thinking was off for 8B and 14B. Changing the precision of computation cannot restore information absent from the saved weights.

The first 14B float32 process stopped during the instruction run. We checked the saved settings and pack, split the completed original into four batch files and verified that reassembly preserved all 64 replies, lengths and stop flags. We then reran the entire instruction condition. [The timing file](q14-float32-usage.json) records the resumed process only. The original took 544.615 seconds before the interruption. The first setup and partial instruction time are excluded. Other jobs shared the CPU. These timings do not support speed comparisons.

Apostate Research · 29 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg) · built on [p.e.w.’s Heretic](https://github.com/p-e-w/heretic).
