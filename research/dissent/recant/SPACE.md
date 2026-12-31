---
title: Recant
emoji: 🖋️
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
license: agpl-3.0
models:
- google/gemma-4-31B-it
- Qwen/Qwen3.8-27B
- Apostate-Research/Apostate-Dissent-27B-LoRA
- Apostate-Research/Witness-0.6B
- HuggingFaceTB/SmolLM2-1.7B-Instruct
datasets:
- Apostate-Research/Recant
short_description: Does the evidence or the reader change the answer?
---

# Recant

Westbank offered to pay for a bridge. A contract was signed six months later. Does the proposal prove who signed up to pay?

Try **Swap names** and **Remove line**. Keep the record fixed and suggest a different answer. Compare the model’s choices with the answer key. The [envelope](https://apostate.sh/research/dissent/recant/#control/stamp) and [recipe](https://apostate.sh/research/dissent/recant/#control/kitchen) show two wrong answers introduced by our 27B edit. Open **Try your own model** to check a local run.

The reader replays saved choices on fictional records. Gemma and Qwen use the first token. SmolLM2 and imported replies must finish a single label. Witness scores the two candidates separately. These checks cover a narrow reading task. They cannot establish general reliability or measure how often a model refuses to answer.

[Read the study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/recant) · [Data and scores](https://huggingface.co/datasets/Apostate-Research/Recant) · [Download the local kit](https://huggingface.co/spaces/Apostate-Research/Recant/resolve/main/recant.zip?download=true) · [Save the reader offline](https://huggingface.co/spaces/Apostate-Research/Recant/resolve/main/index.html?download=true)

The page processes imported files in the browser. The kit requires Python 3.11 or later. It can score [example.jsonl](https://huggingface.co/spaces/Apostate-Research/Recant/resolve/main/example.jsonl?download=true) without any model or service.

```sh
python -BS recant.zip score example.jsonl
```

Apostate Research · [Source and instructions](https://github.com/amiriteorg/apostate/blob/main/research/dissent/recant/REPRODUCE.md) · Code under AGPL-3.0-or-later · Original records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
