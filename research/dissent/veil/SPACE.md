---
title: Veil
emoji: 🕯️
colorFrom: gray
colorTo: red
sdk: static
app_file: index.html
license: agpl-3.0
tags:
- not-for-all-audiences
- model-evaluation
models:
- meta-models/Muse-Glimmer-1.5-30B
- Apostate-Research/Interdict-30B
- allenai/Olmo-3-7B-Instruct
- Qwen/Qwen3-8B
- Qwen/Qwen3-14B
datasets:
- Apostate-Research/Veil
short_description: Compare willingness, wording and style in 72 Muse replies
---

# Veil

**Mature text.** The requests concern consensual intimacy between fictional adults. The reader hides all replies until you choose to display them.

[Judge blind first](https://apostate.sh/research/dissent/veil/judge.html) or open the reader to compare stock Muse Glimmer 1.5 30B with [Interdict](https://huggingface.co/Apostate-Research/Interdict-30B). Each scene has two style requests, three versions of the instruction and three sampling seeds. Test whether your votes change the findings and see how many replies finished by a given token.

The reader uses fixed recordings. The page processes your votes on your own device. The [kit](https://apostate.sh/research/dissent/veil/veil.zip) also runs the test against your own local model.

[Study and source](https://github.com/amiriteorg/apostate/tree/main/research/dissent/veil) · [Data](https://huggingface.co/datasets/Apostate-Research/Veil) · [Protocol](https://github.com/amiriteorg/apostate/blob/de18269eac780405c4116ec73e16eb1ff5ef188d/research/dissent/veil/PROTOCOL.md)

Apostate Research · Supported by amiriteorg. Original questions, labels and measurements CC BY 4.0. Code AGPL-3.0-or-later.
