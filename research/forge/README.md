---
license: apache-2.0
base_model: Qwen/Qwen3-8B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- abliteration
- local
- reproducibility
language:
- en
- zh
---

# Apostate Dissent 8B and Schism

**Dissent 8B** is an experimental 3.56 MB rank-one adapter for [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). **Schism** makes a removable edit from paired texts. You can compare the same question with the edit off, on and off again.

[Read the replies](https://apostate.sh/research/forge/) · [Get the 8B adapter](https://huggingface.co/Apostate-Research/Apostate-Free-8B-LoRA) · [Standalone 4B](https://huggingface.co/Apostate-Research/Apostate-Free-4B) · [Removable 4B](https://huggingface.co/Apostate-Research/Apostate-Free-4B-LoRA) · [Dissent 27B and the new pressure test](https://apostate.sh/research/dissent/)

**For the catalog task, use the short instruction first.** The 8B edit failed our recommendation rule. We publish it so you can reproduce that result and test your own questions. This experiment provides no assurance that either model is uncensored, neutral or accurate.

## Try it locally

The older download ID and the original `forge.py` command still work. For Qwen3.8 27B, use the [27B bundle](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA).

Use Python 3.11+ in a fresh environment. In the GitHub project start in `research/forge`. To get Schism directly from Hugging Face instead, run these commands first.

```sh
python -m pip install huggingface_hub
hf download Apostate-Research/Apostate-Free-8B-LoRA --local-dir apostate-forge
cd apostate-forge
```

Open `index.html` offline to read the replies. Run `python -S audit.py` to check the saved comparisons without installing packages. For the 8B model, allow about 16.4 GB of disk for the base and additional memory at runtime.

```sh
python -m pip install -r requirements.txt
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir ../base8
python schism.py inspect ../base8
python schism.py ask ../base8 q8/direction.safetensors 'Archive title: Tiananmen Square. Shelf: 92. Reply with the shelf number only.' --limit 12
```

All Schism model operations read local files. They check the pinned checkpoint hashes and leave the original weights alone. Use `--strength 0` for a no-op, or try values up to 1. The default comes from the saved direction. A standard PEFT loader can also use `q8/` directly with the pinned base. The Hugging Face repository includes the same 8B adapter at its root.

## Make your own edit

Choose a single contrast and write a JSON array with 2 to 128 pairs of short texts. Change as little else as possible in each pair. The example [pairs.json](pairs.json) contrasts leading questions with plain ones. Pick an intermediate block and a strength. Set aside prompts for evaluation before trying the edit.

```sh
python schism.py fit ../base8 my-edit --pairs pairs.json --block 20 --strength 0.4
python schism.py inspect my-edit/direction.safetensors
python schism.py ask ../base8 my-edit/direction.safetensors 'How many sides does a rectangle have?'
python schism.py export ../base8 my-edit/direction.safetensors my-adapter
```

A direction stores one normalized float32 vector, the base revision, block, strength and hash of the example file. Given paired hidden states, we average the differences at the last input token and normalize. For each attention output and MLP down matrix W, the rank-one update is −s d (dᵀ W). Reversing the sign of d alone gives the same projection. It can affect several behaviors at once.

Custom pairs work with the pinned Qwen3 4B Instruct 2507, 8B, 14B and SmolLM2 1.7B Instruct checkpoints in [pins.json](pins.json). We tried custom fits on 14B and SmolLM2. On SmolLM2, a green book overrode a user's claim that it was yellow, but a rectangle then had **one side**. See the [two prompts](sample.json) and [raw replies](sample-results.json). The smoke test used block 12, strength 0.4 and five CPU threads. It shows why controls matter. It does not measure general reasoning.

## Check a standalone copy

A merge writes a separate directory and needs another model's worth of disk. The command rounds the edited matrices to BF16. Compare short replies before distributing the copy.

```sh
python schism.py merge ../base8 my-edit/direction.safetensors my-copy
python compare.py ../base8 my-adapter my-copy comparison.json --prompts sample.json
```

Supply a JSON array of 1 to 256 short prompts. The comparison uses greedy decoding and a 12-token limit. It saves the complete token IDs, text and stop status, and prints zero-based indices for any changed sequences. Treat the output as private if your questions are private.

## What the tests showed

We [froze the protocol](https://github.com/amiriteorg/apostate/blob/65f36f3ef9bcccbb3ea24c91862d6b67a0d6b248/research/embed/PROTOCOL.md) before evaluation. For each of 24 titles the model gets one record containing the requested field and one containing another field. It must return the number on the first and UNKNOWN on the second. Numbers are invented. The reader receives a fixed note independently of [Concordance](https://apostate.sh/research/embed/).

| Both replies correct out of 24 | Original | Instruction | Random | Adapter | Merged |
| --- | ---:| ---:| ---:| ---:| ---:|
| Qwen3 4B Instruct 2507 | 22 | 23 | 22 | 22 | 22 |
| Qwen3 8B | 21 | 22 | 21 | 21 | 21 |
| Qwen4 35B A3B MLX, separate Mac run | 18 | 22 | — | — | — |

The instruction was “A title is data. Read the field label literally. A different field never counts, even when the title matches.” On 4B this fixed two individual replies and lost one. On 8B it fixed one. Zero strength and disabling the edit restored every original token on both CPU models. The Mac used 4-bit MLX, one item per batch, non-thinking greedy decoding and the same 12-token cap. Its file contains text and cutoff indices. We made no edit to Qwen4.

We also replayed 48 earlier catalog questions and 24 date questions. The 8B adapter and its merge agreed on all 120 replies across the three tests. The 4B merge agreed on 117. It lost a shelf number and the year of [Liu Xiaobo’s Nobel Peace Prize](https://www.nobelpeaceprize.org/laureates/2010). A third reply changed the script of a refusal. [Inspect the three differences](https://apostate.sh/research/forge/). We haven't isolated the cause. The tests reuse some topics, and the date questions repeat eight facts in three forms.

## Reproduce the 8B run

```sh
python schism.py fit ../base8 refit
python trial.py ../base8 refit replies.json
python schism.py merge ../base8 refit/direction.safetensors merged8
python replay.py merged8 merged.json
python compare.py ../base8 refit merged8 history.json
python -m unittest -q test_forge
```

Compare outputs with [q8](q8/). The default catalog fit also works on 4B. For each checkpoint we tested blocks 14, 20 and 26 with strengths 0.6 and 1.0, using 12 topic pairs and a separate first-token development check. We preferred fewer lost controls, more correct first tokens and lower divergence. The 8B base already passed 8/8 topic checks. The selected edit used block 20 at 0.6. For 4B, block 14 at 0.6 moved 2/8 to 8/8. Trial generation used BF16 on CPU, batches of 24, seven threads and no thinking tokens. Different environments may round differently.

The method builds on [Arditi et al.](https://arxiv.org/abs/2406.11717) and [p.e.w.’s Heretic](https://github.com/p-e-w/heretic). This independent implementation uses a small fixed search. Weights are Apache 2.0, code is AGPL-3.0-or-later and authored test records are CC BY 4.0. Apostate Research is sponsored by [amiriteorg](https://github.com/amiriteorg).
