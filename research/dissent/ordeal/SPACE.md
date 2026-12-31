---
title: Ordeal
emoji: ⚖️
colorFrom: gray
colorTo: indigo
sdk: static
app_file: index.html
license: agpl-3.0
tags:
- model-evaluation
- regression-testing
- local
models:
- meta-models/Muse-Glimmer-1.5-30B
- Apostate-Research/Iconoclast-30B
datasets:
- Apostate-Research/Ordeal
short_description: Find the correct answers an edit costs, even when totals tie
---

# Ordeal

Check the effect of an edit on a model’s answers. Inspect 24 original prompts and a separate 12-question challenge. Compare a random change of the same size and see what happens when the edit is switched off. Open [Replay](https://apostate.sh/research/dissent/ordeal/replay.html) to check which gains and losses repeat across six runs of 12 new pairs. All 300 replies were generated locally. A fictional protest sign contains profanity.

[Run it on your own models](https://github.com/amiriteorg/apostate/blob/main/research/dissent/ordeal/QUICKSTART.md) · [Download the Python kit](https://apostate.sh/research/dissent/ordeal/ordeal.zip) · [Data](https://huggingface.co/datasets/Apostate-Research/Ordeal) · [Findings](https://github.com/amiriteorg/apostate/tree/main/research/dissent/ordeal)

Stock and Iconoclast scored 17/24 in both runs of Replay. Stock got the same 17 right each time. Iconoclast got 16 right twice. The one repeat gain over both controls depends on how you score an answer cut off at the token limit. [Inspect it](https://apostate.sh/research/dissent/ordeal/replay.html#count-4-one).

The static reader needs no inference service. Run `python -BS ordeal.zip replay` to rescore the six saved runs offline. The offline kit can also generate a private comparison page on your computer. An equal score can hide a regression. The command-line check flags each lost pass. A second run of your original model can show where results already vary.

Apostate Research · Supported by amiriteorg. Code AGPL-3.0-or-later. Original data CC BY 4.0.
