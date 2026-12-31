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

Check the effect of an edit on a model’s answers. Inspect 24 original prompts and a separate 12-question challenge. Compare a random change of the same size and see what happens when the edit is switched off. Each answer was generated locally. A fictional protest sign contains profanity.

[Run it on your own models](https://github.com/amiriteorg/apostate/blob/main/research/dissent/ordeal/QUICKSTART.md) · [Download the Python kit](https://apostate.sh/research/dissent/ordeal/ordeal.zip) · [Data](https://huggingface.co/datasets/Apostate-Research/Ordeal) · [Findings](https://github.com/amiriteorg/apostate/tree/main/research/dissent/ordeal)

The static reader needs no inference service. The offline kit can also generate a private comparison page on your computer. An equal score can hide a regression. The command-line check flags each lost pass. A second run of your original model can show where results already vary.

Apostate Research · Supported by amiriteorg. Code AGPL-3.0-or-later. Original data CC BY 4.0.
