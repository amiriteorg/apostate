---
title: Vigil
emoji: 🕯️
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
license: agpl-3.0
models:
- Qwen/Qwen3.8-27B
- Apostate-Research/Scruple-27B
- Apostate-Research/Vigil-27B
- HuggingFaceTB/SmolLM2-1.7B-Instruct
datasets:
- Apostate-Research/Vigil
short_description: Can one word change when a model admits it lacks an answer?
---

# Vigil

Ask two questions about the same passage. One has an answer. Change the word the model should use when the passage falls short. Where does it make a difference?

Compare saved replies from Qwen3.8 27B and two reversible adapters. See the first token where an edit changes the reply. Try the capitalisation check on SmolLM2, or open a file from your own local model.

[Study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/vigil) · [Weights](https://huggingface.co/Apostate-Research/Vigil-27B) · [Dataset](https://huggingface.co/datasets/Apostate-Research/Vigil) · [Save the page](https://huggingface.co/spaces/Apostate-Research/Vigil/resolve/main/index.html?download=true) · [Download the kit](https://huggingface.co/spaces/Apostate-Research/Vigil/resolve/main/vigil.zip?download=true)

With Python 3.11 or later, leave the kit zipped.

```sh
python -BS vigil.zip
python -BS vigil.zip adapters weights
python -BS vigil.zip local MODEL mine.jsonl --port 8080
```

The final command needs a compatible chat server on your machine. Pick its port and model ID. Load `mine.jsonl` in **Compare your local model**. The reader works in memory. It does not send your file anywhere. No checkpoint is hosted by this page.

Apostate Research. Code AGPL-3.0-or-later. The paired questions and passages are adapted from [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar, Jia and Liang with text from Wikipedia contributors. Adapted data [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Attribution and changes](https://huggingface.co/datasets/Apostate-Research/Vigil/blob/main/NOTICE.md).
