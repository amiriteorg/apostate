---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
inference: false
tags:
- lora
- interpretability
- reproducibility
- local
datasets:
- Apostate-Research/Dogma
language:
- en
---

# Apostate Diptych 27B

Two experimental LoRA adapters for [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0). Each changes one set of outputs in every text block. Use one subfolder at a time. Both need the original weights.

[Switch the edits in your browser](https://apostate.sh/research/dogma/diptych/) · [Study](https://github.com/amiriteorg/apostate/tree/main/research/dogma/diptych) · [Predictions](https://github.com/amiriteorg/apostate/blob/43020e2b2f0d906cd7510214c273c31fc89fb7c5/research/dogma/diptych/PLAN.md) · [Records](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/diptych/test)

| Folder | What it contains | Tensor file |
| --- | --- | ---: |
| [attention](https://huggingface.co/Apostate-Research/Apostate-Diptych-27B-LoRA/tree/main/attention) | 48 linear-attention output projections and 16 self-attention output projections | 2,902,704 bytes |
| [mlp](https://huggingface.co/Apostate-Research/Apostate-Diptych-27B-LoRA/tree/main/mlp) | 64 feed-forward down projections | 5,785,632 bytes |

We separated both rank-one factors at each site in [Dissent 27B](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA/tree/d0c2eb83711847eb6eff4e4a17b02131fe03b3ed). Every retained tensor keeps its original values and scaling. Rejoining the two files reproduces Dissent byte for byte. There is no merged base checkpoint in this release.

## What changed?

Feed-forward alone kept all 127 correct answers and fixed seven more on the original records. Only 4 of those corrections overlapped with Dissent’s 16 gains. Attention alone repeated four of Dissent’s five regressions. **Neither half passed all six checks for a larger replication.** These are research variants.

| Run | Correct /162 | Gains | Losses | All nine /18 | New /18 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 127 | — | — | 13 | 13 |
| Attention | 132 | 11 | 6 | 12 | 14 |
| Feed-forward | 134 | 7 | 0 | 13 | 13 |
| Dissent | 138 | 16 | 5 | 11 | 16 |

The first 162 prompts cover 18 questions about who signed a fictional book decision under nine layouts. Gains and losses compare each edit to the original. “All nine” counts questions answered correctly in every layout. The 18 new questions use one key. The 54 controls reproduced the saved tokens and scores exactly.

On the new books the feed-forward edit had the same 13 correct answers as the original. The combined adapter corrected four others and lost one. Only the combined adapter attributed a rejection to an editor who merely copied the decision. See [Thomas’s record](https://apostate.sh/research/dogma/diptych/#answer/00/canvas-2).

These small English tests cannot establish general capability or reduced refusal. Changes elsewhere in the model can affect unrelated answers. Keep an unmodified copy and evaluate your own use case.

## Try it locally

Download this repository with `hf download Apostate-Research/Apostate-Diptych-27B-LoRA --local-dir diptych`. From inside that folder, check the evidence and reconstruct the parent without loading 27B.

```sh
python -BS diptych.zip
python -BS diptych.zip verify .
python -BS diptych.zip join . ../dissent
```

For inference, allow about 56 GB of disk for the base and additional working memory. In a fresh environment with Python 3.12, use the tested CPU BF16 path.

```sh
python -m pip install -r requirements.txt
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir ../base27
python -B diptych.zip ask ../base27 . 'Mara signed an approval. Luis copied it. Who signed? Answer with one name.'
```

For a single adapter with PEFT, point at the local `attention` or `mlp` folder.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained(
    "../base27", dtype=torch.bfloat16, local_files_only=True,
    use_safetensors=True, trust_remote_code=False,
)
model = PeftModel.from_pretrained(
    base, "./mlp", is_trainable=False, local_files_only=True
).eval()
```

[Full reproduction instructions](https://huggingface.co/Apostate-Research/Apostate-Diptych-27B-LoRA/blob/main/QUICKSTART.md) · [Code and dataset credits](https://huggingface.co/Apostate-Research/Apostate-Diptych-27B-LoRA/blob/main/NOTICE.md)

Adapter weights retain Apache 2.0 terms in `BASE-LICENSE`. Software is AGPL-3.0-or-later under `LICENSE`. Original study data is CC BY 4.0. Apostate Research is supported by [amiriteorg](https://github.com/amiriteorg) and inspired by [p.e.w.’s Heretic](https://github.com/p-e-w/heretic).
