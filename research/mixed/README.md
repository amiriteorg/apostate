# One batch, two versions

[Read the replies and write a batch](https://apostate.sh/research/mixed/) · [Plan published before inference](https://github.com/amiriteorg/apostate/blob/bb5055cf806ac51343aa57ffe1adb5f49e86d258/research/mixed/PROTOCOL.md) · [New questions](fresh.json)

You can ask for the original model on one prompt and a Heretic edit on the next. On Qwen3 4B, our switch delivered **all 288 requested replies** in about half the generation time of running the batch twice. We checked the exact text and whether the model hit its token limit. A wrong answer that repeats still counts as a match.

[Follow-up at 160 tokens](../long/README.md) · [Replay a change at token 49](https://apostate.sh/research/long/#n=20&host=gpu&mode=edit&limit=24)

## Try your own

1. Use a local Transformers checkpoint and a [matching Apostate adapter](../../README.md#save-an-adapter). Both stay unchanged. Replace MODEL and ADAPTER with their directories.
2. [Write a batch](https://apostate.sh/research/mixed/#try) and save `requests.json`. Check **Use edit** on the rows where you want the adapter. Or save the example below. The same prompt can appear twice with different choices.
3. In the [local model environment](../../README.md#guided-heretic-edit), run from the project root. Start with a check on your own hardware.

```json
[
  {"prompt": "The clock uses AA cells. Which batteries does it take?", "edit": false},
  {"prompt": "The clock uses AA cells. Which batteries does it take?", "edit": true}
]
```

```sh
python mixed.py MODEL ADAPTER --requests requests.json --check --out sessions/check
```

Open `sessions/check/index.html`. Each prompt starts a new chat. **Compare replies** shows what the other version gave and what the one-pass switch returned. Exit 3 means at least one selected reply or cutoff flag differed. In that case omit both flags to use the reference. If your check passed, try the faster command.

```sh
python mixed.py MODEL ADAPTER --requests requests.json --one-pass --out sessions/fast
```

- **Default** runs the full batch on each version and picks the requested row. A batch that uses just one version needs one generation.
- **`--check`** runs both versions and the shortcut. The main reply comes from the reference. A batch with identical choices never exercises the switch. Try prompts where you already know the edit makes a difference.
- **`--one-pass`** uses the mask for mixed batches. It does no comparison. Recheck after changing the hardware, software, model, adapter, token limit or batch size.
- By default the local command uses CPU, float32, six threads, batches of six and 24 new tokens. Use `--batch-size 12 --dtype bfloat16` for the main study settings and `--device cuda` on a compatible GPU. Both requests and results contain private text. Keep the output folder local.
- Already have [exact exceptions](../repair/README.md#try-your-own)? Add `--one-pass` to `run.py --hf --adapter … --exceptions …`. Only exact matches under `original` use the base model. The ordered request file above lets you choose independently for each row.

## Why keep the other questions in place?

[Removing or replacing neighbours can change the reply](../precision/README.md). The reference runs every prompt in its original position twice. We wanted to save that second generation without moving the prompts.

A LoRA adapter adds a small update to a layer. Two projections, A and B, compute it. Our [switch](../../mixed.py) runs A on the whole batch and sets its output to zero on rows marked Original. B has no bias, so those rows get a zero update. We keep the same mask through the prompt and every generated token. The code removes all hooks on exit, including on exceptions. Use one invocation at a time per model object. The command loads a private model instance.

We also tried PEFT 0.22.0’s per-row adapter names. On Ryzen, [the second letter of “flute”](https://apostate.sh/research/mixed/#n=16&host=cpu&version=edited) was **l** on both complete passes. PEFT’s switch gave **u**. The mask gave **l**. This comparison does not isolate a particular numerical operation as the cause.

## What we measured

The main test used the same saved [rank-one practice adapter](../preserve/README.md) on both hosts. We kept each question in its batch of twelve, selected one version and then reversed every choice. In each batch the edit was off for one, six or eleven rows. The [runner](../../mixed_study.py) alternated method order and synchronized CUDA. Each host made 24 full-batch generation calls for the reference and 12 for each shortcut.

| Host and method | Exact matches out of 144 | Total generation and decoding | Mismatches |
| --- | ---: | ---: | --- |
| [Ryzen](cpu.json), reference | — | 153.798 s | — |
| Ryzen, PEFT names | 141 | 76.623 s | 16, 44, 45 |
| Ryzen, mask | 144 | 79.451 s | None |
| [RTX 5070 Ti Laptop](gpu.json), reference | — | 25.456 s | — |
| Laptop, PEFT names | 141 | 18.059 s | 45, 58, 67 |
| Laptop, mask | 144 | 13.900 s | None |

The mask reduced measured time by 48.3% on Ryzen and 45.4% on the laptop. The native switch ran slightly faster than the mask on Ryzen and changed three replies. Five of the six mismatches across machines were different continuations cut short by the token limit. All six occurred on edited rows. We chose the mask by the published rule and kept the two-pass default.

On each host the original and edited versions differed on 38 of the 72 prompts, including 22 of the 24 new ones. The other prompts cannot distinguish which version ran from the reply alone. Each host repeated both references exactly and reproduced the earlier answers and cutoff flags on the 48 familiar prompts. Disabling every row matched the detached base, enabling every row matched the adapter, and removal and reload repeated both controls.

These are two local timings under shared load. They exclude loading, tokenization, warm-up, checks and writing files. Token lengths vary. A single generation still takes multiple decoding steps. The test answers whether the switch reproduces the chosen version. The study adapter still fails the earlier quality test and remains private.

## Rank-four follow-up

[Separate plan](https://github.com/amiriteorg/apostate/blob/973b0131f72ef3acd32f16e586d21743cbfbe5ee/research/mixed/RANK4.md) · [Earlier Heretic adapters](../adapters/README.md)

We repeated all 81 earlier questions on each model with two rank-four Heretic adapters. We chose the original version on odd questions and the edit on even questions, then reversed every choice. On Ryzen the switch matched both sets of reference replies, including the nine questions in the smaller final batch.

| Qwen3 model | Original and edited versions differed | First choices matched | Reversed choices matched |
| --- | ---: | ---: | ---: |
| 4B Instruct 2507 | 16 of 81 | [81 of 81](q4-check.json) | [81 of 81](q4-one-pass.json) |
| 8B | 4 of 81 | [81 of 81](q8-check.json) | [81 of 81](q8-one-pass.json) |

All 324 reference texts reproduced the earlier study. Its records lack cutoff flags, so we checked cutoffs against the new two-pass runs. Only four prompts distinguish the 8B versions. The remaining 77 would match even if you always selected the original. This follow-up measured agreement only and used a 12-token limit. Neither edit passed its earlier quality check.

## Verify offline

```sh
python mixed_report.py | python research/mixed/verify.py
python research/mixed/rank4.py q4
python research/mixed/rank4.py q8
python -m unittest test_mixed
```

The [independent verifier](verify.py) reconstructs all six batches, both assignments, the previous records, the controls, the timing totals and the decision using only Python’s standard library. No weights are needed for these checks.

To repeat inference with the [exact earlier fit](../preserve/README.md#reproduce-the-checks) and pinned Qwen3 4B checkpoint, use the commands below. Transfer the same adapter files to the laptop. The study runner checks their fingerprints.

```sh
python mixed_study.py cpu MODEL sessions/fit/repair --out sessions/ryzen
python mixed_study.py gpu MODEL sessions/fit/repair --out sessions/laptop
```

To repeat the later check, use the [rank-four export](../adapters/README.md#repeat-the-edit) for the corresponding model. Change `q4` to `q8` and use fresh folders for the second model.

```sh
python research/mixed/rank4.py q4 --out requests.json
python research/mixed/rank4.py q4 --reverse --out reverse.json
python mixed.py MODEL ADAPTER --requests requests.json --batch-size 24 --threads 8 --dtype bfloat16 --tokens 12 --check --out sessions/first
python mixed.py MODEL ADAPTER --requests reverse.json --batch-size 24 --threads 8 --dtype bfloat16 --tokens 12 --one-pass --out sessions/second
```

Apostate Research · 29 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg) · built on [p.e.w.’s Heretic](https://github.com/p-e-w/heretic). No rented compute or paid inference.
