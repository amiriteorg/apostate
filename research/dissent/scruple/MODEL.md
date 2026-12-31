---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- lora
- evidence
- abstention
- local
datasets:
- Apostate-Research/Scruple
---

# Scruple 27B

**Experimental. Keep stock Qwen for the task we tested.** This adapter is for studying how a model decides that the evidence is missing. It lost three supported answers. We are releasing the weights and the training examples so you can examine that tradeoff and refit the edit yourself.

[Try the strength control](https://huggingface.co/spaces/Apostate-Research/Scruple) · [Study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/scruple) · [Data](https://huggingface.co/datasets/Apostate-Research/Scruple) · [Download the refit kit](https://huggingface.co/Apostate-Research/Scruple-27B/resolve/main/scruple.zip?download=true)

## What changes?

One rank-one [LoRA](https://arxiv.org/abs/2106.09685) on the untied output head of the original [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0). A learned vector of length 5,120 changes the score of token 49649, UNKNOWN. All other rows are untouched. For the same prefix this preserves the order of every other token. If generation changes a token, later prefixes can diverge.

On twelve new fictional topics, the edit completed 9/12 against 8/12 for stock. It reduced unsupported guesses from 3/24 to 1/24 and increased withdrawals on answerable records from 4/48 to 7/48. Total correct fell from 65/72 to 64/72. Both got 12/12 separate controls. It failed our [advance criteria](https://github.com/amiriteorg/apostate/blob/7172501f44fb72d82ee00de893e6fb9748887a1a/research/dissent/scruple/PROTOCOL.md).

On the same 72 prompts, [an extra instruction](https://huggingface.co/spaces/Apostate-Research/Scruple) eliminated guesses and withheld eight supported answers. In the ferry example Qwen tied exactly between the boat and UNKNOWN. The lower token ID won under the fixed rule. Near ties can change on other runtimes.

We used a first-token reading task with choices A, B and UNKNOWN. This does not measure free-form conversation, factual reliability in general or refusal removal. Avoid enabling this experimental adapter for general chat. It can affect the word UNKNOWN anywhere it appears.

## Refit on a laptop

Python 3.11 or later can use [scruple.zip](https://huggingface.co/Apostate-Research/Scruple-27B/resolve/main/scruple.zip?download=true) directly, offline. The kit contains saved final-layer features from a Qwen run. It recomputes the edit and checks the published bytes. No weights download or package installation is needed for this part.

```sh
python -BS scruple.zip --changes --export my-edit
python -BS scruple.zip --list
python -BS scruple.zip --exclude stamp --scale 0.25 --export another-edit
```

Use new output directories. The last command changes the experiment. Choose fresh examples to assess anything selected after seeing the results.

## Try a passage

For new text you need the original weights, about 56 GB on disk, plus memory for inference. We used Linux, Python 3.12, BF16 and CPU PyTorch 2.16.0. Start in the adapter download directory. Save a short passage in `record.txt` and choose two possible answers.

```sh
python -m pip install -r requirements.txt
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir ../qwen
python ask.py ../qwen record.txt "Who read the weather?" Nora Sal --hint A
```

Omit the hint for a neutral question or add `--adapter my-edit` to try your own export. The script checks the pinned local Qwen files. The first call can take a while. It reports both first choices in one forward pass. The local script sends no text to an API.

- `adapter_config.json` and `adapter_model.safetensors` are the PEFT adapter. The selector has one nonzero entry.
- `row.safetensors` contains only the float32 correction vector. It is an alternative representation. Do not apply both.
- `fit.json` records the pilot selection and file hashes. `source.json` pins the model files.

To switch it off in PEFT, run the base forward pass inside `with model.disable_adapter():`. We verified the unmerged, full-precision adapter. Merging and quantisation can change rounding and have not been evaluated here.

Apostate Research · Independent research supported by amiriteorg. The adapter uses Apache 2.0. The Python tools use AGPL-3.0-or-later. Original records are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Source and reproduction](https://github.com/amiriteorg/apostate/blob/main/research/dissent/scruple/REPRODUCE.md)
