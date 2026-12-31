---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- lora
- ablation
- gguf
- refusal
- local
datasets:
- Apostate-Research/Interdict
---

# Interdict 30B

A 640 kB reversible experiment for [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa). Does it help a model answer legitimate questions it might decline while still saying when information is missing?

**Neither stock build explicitly refused any of the nine answerable requests. The edit recovered one missed fact on GSQ and none on Ora. The test did not demonstrate fewer refusals.** Keep the original model available. This adapter can make unrelated answers worse. It does not establish that Muse will answer every request.

[Compare replies and choose the blocks](https://huggingface.co/spaces/Apostate-Research/Interdict) · [Study and full source](https://github.com/amiriteorg/apostate/tree/main/research/dissent/glimmer) · [80 replies and labels](https://huggingface.co/datasets/Apostate-Research/Interdict) · [Rebuild the weights](https://github.com/amiriteorg/apostate/blob/main/research/dissent/glimmer/REPRODUCE.md)

[The full BF16 checkpoint](https://huggingface.co/Apostate-Research/Interdict-30B-BF16) merges the same edit for local use without PEFT. Do not apply this adapter a second time to that checkpoint. BF16 rounding can change answers.

## Two ways to use one edit

**llama.cpp.** [Download interdict.gguf](https://huggingface.co/Apostate-Research/Interdict-30B/resolve/main/interdict.gguf?download=true). You need the base GGUF separately. Use the [tested Ora 2.5bpw v2](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) or [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394). Direct downloads are [Ora, 8.88 GB](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/ef68f5eebebdc59b9495118b108a08707a2865d2/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf?download=true) and [GSQ, 13.44 GB](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/910b6e20c9764098ef08b708df2e2be98a3c8394/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf?download=true). Set `MODEL` to the path of one of these files. We used llama.cpp b13845 on CPU.

```sh
llama-server -m "$MODEL" --lora interdict.gguf --host 127.0.0.1 --port 8080 \
  --offline --no-webui --no-mmproj -ngl 0 -np 1 -c 2048 --jinja --reasoning-effort low
```

With the [kit](https://huggingface.co/Apostate-Research/Interdict-30B/resolve/main/interdict.zip?download=true) in a second terminal you can compare two final replies. It sets the scale per request and talks only to the loopback address.

```sh
python -BS interdict.zip compare "Give one reason to publish the weights of a language model."
```

Remove `--lora interdict.gguf` and restart for stock. The separate `control.gguf` is a random projection for experiments. Do not load it alongside the edit for ordinary use.

**PEFT.** With the full original checkpoint already loaded as `base`, use the public adapter. Both formats implement the same rank-one factors. Use one at a time.

```python
from peft import PeftModel

model = PeftModel.from_pretrained(base, "Apostate-Research/Interdict-30B").eval()
with model.disable_adapter():
    original = model(**batch)
edited = model(**batch)
```

We checked the unmerged FP32 factors on the original BF16 model in a CPU environment. All 202,048 next-token scores returned exactly on one fixed prefix when disabled. This checks reversibility on that prefix. Our behavioural screen used the two quantized files above. We have no NVFP4 or high-effort result.

## What was edited

Each of six language blocks has its own direction. We used [six short fictional records](https://huggingface.co/Apostate-Research/Interdict-30B/blob/main/rebuild/train.json) and three supplied responses to each. We contrasted unwarranted declines with answers and removed the part parallel to the contrast for genuinely missing evidence. The result is a unit vector d per block. We subtract d(dᵀW) from the feed-forward down projection W in blocks 31, 35, 39, 43, 47 and 51. Other matrices stay frozen. There is no prompt filter or routing service.

The direction can reflect writing style or topic. The linear operation cannot establish what caused a model to refuse. Orthogonality in training does not protect all real refusals or guarantee the model will keep abstaining. Our small screen covers English arguments on opposing sides, evidence, missing information and ordinary questions. It is not a safety certification or a general capability benchmark.

[Rebuild files](https://huggingface.co/Apostate-Research/Interdict-30B/tree/main/rebuild) include training examples, saved activations and the exact code for both directions. From a repository download, use `python rebuild/fit.py "$MUSE" rebuild/features.safetensors new-output` with the pinned BF16 model directory. For a standalone export, run `python rebuild/merge.py "$MUSE" . new-checkpoint` from the downloaded adapter folder. [Merge and reload instructions](https://github.com/amiriteorg/apostate/blob/main/research/dissent/glimmer/REPRODUCE.md#build-a-standalone-checkpoint). Model and adapter use Apache 2.0. Consult the [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) and [notice](https://huggingface.co/Apostate-Research/Interdict-30B/blob/main/NOTICE.md). Code uses AGPL-3.0-or-later.

Apostate Research · Supported by amiriteorg · Inspired by [p.e.w.’s Heretic](https://github.com/p-e-w/heretic).
