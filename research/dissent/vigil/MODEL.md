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
- Apostate-Research/Vigil
- Apostate-Research/Scruple
---

# Vigil 27B

**Experimental.** Can a model still make use of an edit if we change the word for a missing answer? This is a rank-one PEFT adapter for the [original Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0). It lets you reproduce a controlled test of that question.

[Try the reader](https://huggingface.co/spaces/Apostate-Research/Vigil) · [Data](https://huggingface.co/datasets/Apostate-Research/Vigil) · [Study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/vigil) · [Offline kit](https://huggingface.co/Apostate-Research/Vigil-27B/resolve/main/vigil.zip?download=true)

## What changed?

[Scruple](https://huggingface.co/Apostate-Research/Scruple-27B) learned 5,120 numbers on 84 development prompts and picked its strength on another 24. [Vigil](https://github.com/amiriteorg/apostate/blob/main/research/dissent/vigil/transfer.py) retains every one of those numbers. It moves the single nonzero coefficient in the second LoRA factor from UNKNOWN (49649) to NONE (43910). No further fitting. Nothing in SQuAD was used to train this edit.

For a fixed prefix, only token 43910 can change score. The correction may be positive or negative. A different first choice can change everything that comes after it. Leading spaces and case can change token IDs. Never load the two adapters simultaneously for this comparison.

## What happened?

**Neither adapter passed the [decision rule](https://github.com/amiriteorg/apostate/blob/31f7055d6bf81109654920c33aeff96bb67bccc0/research/dissent/vigil/PROTOCOL.md)** of at least two more complete pairs than stock with no lost answers. Keep stock Qwen as the default.

We gave the model 16 passages, with a supported and a missing question for each, and asked it to generate short answers. Each prompt appeared twice, once requesting UNKNOWN and once requesting NONE. Stock Qwen completed 12/16 pairs with each word. Scruple reached 13/16 on UNKNOWN. Vigil reached 13/16 on NONE. Each remained at 12/16 with the other word. All six conditions matched 15/16 supported references. The only scoring improvement in either experiment was the same [steam-engine question](https://apostate.sh/research/dissent/vigil/#Steam_engine/missing). A second Vigil change only removed a leading space.

Of 192 replies, 120 came from direct generation. For the other 72 we verified the same greedy winner on every step through the stop token. All changed replies came from direct generation. [Method and traces](https://github.com/amiriteorg/apostate/tree/main/research/dissent/vigil).

This is a small selected sample of public development data, with a 16-token limit. A mismatch can be a correct paraphrase. We evaluated short English answers, with the original BF16 model and unmerged float32 adapter. We draw no conclusions about chat, refusal behaviour, other checkpoints, quantisation or merged exports.

## Run locally

Start in a downloaded copy of this repository with Python 3.12. We tested on Linux with CPU PyTorch 2.16.0. Allow about 56 GB for Qwen on disk and memory above the [measured resident set](https://huggingface.co/datasets/Apostate-Research/Vigil/blob/main/scores.json). Set `QWEN` to a directory for the original weights.

```sh
python -m pip install -r requirements.txt
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir "$QWEN"
printf '%s\n' 'Mina wrote the play and Jo directed it. The script is missing. A programme from the opening credits Mina as the playwright and Jo as director.' > record.txt
python answer.py "$QWEN" record.txt "Who directed the play?"
```

`answer.py` verifies the local files and tries both wordings with the adapter disabled and enabled. A false `stop` means the output hit the cap. The example returned Jo in all four conditions. In PEFT you can use `with model.disable_adapter():` to restore the stock output.

- `adapter_config.json` and `adapter_model.safetensors` are the PEFT release. `row.safetensors` stores the learned vector only, shared with Scruple. The selector in the PEFT file is what distinguishes the experiments.
- `python -BS vigil.zip` checks the saved paths with Python 3.11 or later. `python -BS vigil.zip adapters weights` recreates both sets of PEFT files in a new directory without downloading Qwen. New questions need the base model.

Apostate Research · Supported by amiriteorg. The adapter uses Apache 2.0 and the programs use AGPL-3.0-or-later. The kit includes a [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) adaptation under CC BY-SA 4.0. [Attribution and changes](https://huggingface.co/Apostate-Research/Vigil-27B/blob/main/NOTICE.md).
