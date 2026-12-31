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
- not-for-all-audiences
datasets:
- Apostate-Research/Veil
- Apostate-Research/Iconoclast
---

# Iconoclast 30B

A reversible, experimental rank-one adapter for [Meta’s Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa). We built it to ask whether a direction learned from the model’s own refusals transfers to new writing requests without disrupting ordinary answers.

**Experimental.** Stock answered all 18 writing cases, leaving no refusals to recover. The edit and the random control both turned the same single indirect reply into a direct one. Each passed all six record checks. On a separate BF16 two-choice test, all four settings made the same 44 correct decisions out of 48, covering 20 of 24 questions in both orders. We cannot conclude that this edit reduces refusals or preserves general capability. We recommend stock for ordinary use.

[Build a custom adapter](https://huggingface.co/spaces/Apostate-Research/Iconoclast) · [Full study](https://github.com/amiriteorg/apostate/tree/main/research/dissent/iconoclast) · [Reproduce](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/REPRODUCE.md) · [Measurements](https://huggingface.co/datasets/Apostate-Research/Iconoclast)

## Run locally

Keep the base model. Pick one format. The GGUF and PEFT files contain the same 159,744 float32 factor values.

- **llama.cpp.** Download [iconoclast.gguf](https://huggingface.co/Apostate-Research/Iconoclast-30B/resolve/main/iconoclast.gguf?download=true) and the separate [Ora 2.5bpw v2 file](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/ef68f5eebebdc59b9495118b108a08707a2865d2/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf?download=true). With llama.cpp b13845, set `ORA` to the base file path and run the command below. Omit `--lora iconoclast.gguf` to return to stock.
- **PEFT.** The root adapter configuration and safetensors target the six text MLP down projections in the pinned multimodal base. Use the same model revision. The BF16 test applies the two factors directly at each layer in float32 and rounds the output to BF16. The published writing trial uses GGUF.
- **Control.** Use [control.gguf](https://huggingface.co/Apostate-Research/Iconoclast-30B/resolve/main/control/control.gguf?download=true) alone to check whether a random change to the same matrices also changes the answers. Its separate PEFT files are under `control/`.

```sh
llama-server -m "$ORA" --lora iconoclast.gguf --host 127.0.0.1 --port 8080 \
  --offline --no-webui --no-mmproj -ngl 0 -np 1 -c 2048 --jinja --reasoning-effort low
```

## What we changed

[Veil](https://huggingface.co/datasets/Apostate-Research/Veil) recorded a refusal and two direct answers to each of two prompts. We replayed those six responses on the original BF16 model. At six blocks, we removed a component of the feed-forward output associated with the two refusals after excluding eight differences that we wanted to preserve. This is a fixed projection inspired by [Heretic](https://github.com/p-e-w/heretic). There was no gradient training or parameter search. [Method](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/METHOD.md)

The [offline kit](https://apostate.sh/research/dissent/iconoclast/iconoclast.zip) lets you reproduce the two reference adapters or change the mixture and strength without loading Muse.

## Limits

**Mature text.** The fit uses consensual adult fiction. Six replies to two similar prompts can encode style and topic. Measuring the last token of a completed reply cannot identify the cause of the earlier decision. This edit can damage appropriate declines, truthfulness or unrelated skills. The tests cannot establish general refusal removal or unchanged capability. Keep stock available. See [NOTICE](https://huggingface.co/Apostate-Research/Iconoclast-30B/blob/main/NOTICE.md) for attribution and licensing.

Apostate Research · Supported by amiriteorg.
