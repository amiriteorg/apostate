---
title: Scruple
emoji: ✒️
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
license: agpl-3.0
models:
- Apostate-Research/Scruple-27B
- Qwen/Qwen3.8-27B
datasets:
- Apostate-Research/Scruple
short_description: Turn one row of a 27B model up or down. See what breaks.
---

# Scruple 27B

Turn up the edit until the model stops guessing. Then check which real answers it took away. Try **Next fix** and **Next new error**. Inspect the scores of the same three tokens at each strength.

This page replays saved first-token decisions in the browser. Download the [offline reader](https://huggingface.co/spaces/Apostate-Research/Scruple/resolve/main/index.html?download=true) and [refit kit](https://huggingface.co/spaces/Apostate-Research/Scruple/resolve/main/scruple.zip?download=true). Python 3.11 or later can rebuild the weights directly from the kit. The full model is needed for new prompts.

```sh
python -BS scruple.zip --changes --export my-edit
```

The published experimental adapter gave fewer unsupported names but lost three supported answers. We recommend stock Qwen on this task. The study covers twelve related English topics.

[Weights](https://huggingface.co/Apostate-Research/Scruple-27B) · [Records and original model traces](https://huggingface.co/datasets/Apostate-Research/Scruple) · [Study and code](https://github.com/amiriteorg/apostate/tree/main/research/dissent/scruple)

Apostate Research · Code AGPL-3.0-or-later · Original records CC BY 4.0 · Adapter Apache 2.0.
