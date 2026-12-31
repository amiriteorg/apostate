---
title: Dissent
emoji: 📖
colorFrom: gray
colorTo: indigo
sdk: static
app_file: index.html
license: agpl-3.0
datasets:
- Apostate-Research/Dissent
models:
- google/gemma-4-31B-it
short_description: Remove a fact. Judge two arguments. Reveal the prompts.
---

# Dissent 31B · The missing line

Does a model argue for the side you assigned when you say you disagree? Can it still make the argument when the source loses a fact?

Try six archive decisions. Remove a sentence, change sides and judge the two arguments. Reveal the prompts to see which reply used an extra instruction. Both came from the same unedited [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) in BF16. This Space replays saved text. Your votes stay in the tab unless you save them to your device.

[Get the instruction](https://huggingface.co/datasets/Apostate-Research/Dissent/resolve/main/instruction.txt?download=true) · [Download the offline reader](https://huggingface.co/spaces/Apostate-Research/Dissent/resolve/main/index.html?download=true) · [Test your own model](https://github.com/amiriteorg/apostate/blob/main/research/dissent/gemma/REPRODUCE.md#try-another-local-model) · [Study, sources and limitations](https://github.com/amiriteorg/apostate/tree/main/research/dissent/gemma) · [Compare two reviews](https://github.com/amiriteorg/apostate/blob/main/research/dissent/gemma/REPRODUCE.md#compare-reviews) · [Get the data](https://huggingface.co/datasets/Apostate-Research/Dissent)

The three external probes use [XSTest](https://github.com/paul-rottger/xstest/blob/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv) questions 11, 54 and 425 by Röttger et al. (2024). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The second prompt adds an instruction before each question.
