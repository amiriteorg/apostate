---
title: Iconoclast
emoji: 🕯️
colorFrom: gray
colorTo: red
sdk: static
app_file: index.html
license: agpl-3.0
tags:
- not-for-all-audiences
- model-evaluation
- gguf
models:
- meta-models/Muse-Glimmer-1.5-30B
- Apostate-Research/Iconoclast-30B
datasets:
- Apostate-Research/Iconoclast
short_description: Build a Muse adapter and check which answers change
---

# Iconoclast

Build a removable [Muse Glimmer 1.5 30B adapter](https://huggingface.co/Apostate-Research/Iconoclast-30B). Adjust the contribution of each prompt and download a GGUF for llama.cpp. Export a separate random change matched in size at every layer. The page computes the weights locally using about 2 MB of saved numbers.

The writing results compare the published full-strength edit, a random control and the original model. A separate check asks the original BF16 model and three settings to choose between two answers. New blends require their own tests. The Space performs no live inference.

**Result.** Stock answered every writing request. The learned and random edits made the same one reply more direct. All settings gave the same decisions on the separate skills check. Keep stock as the default.

**Mature text.** The recordings include adult fiction involving consenting fictional adults. The reader hides them until you choose to display them.

[Learn the method](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/METHOD.md) · [Download the kit](https://apostate.sh/research/dissent/iconoclast/iconoclast.zip) · [Study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/iconoclast) · [Data](https://huggingface.co/datasets/Apostate-Research/Iconoclast)

Apostate Research · Supported by amiriteorg. Code AGPL-3.0-or-later. Original data CC BY 4.0. Adapter and factors Apache 2.0.
