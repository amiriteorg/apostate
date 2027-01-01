# Diptych · Run locally

## No weights needed

[Download diptych.zip](https://apostate.sh/research/dogma/diptych/diptych.zip). Use Python 3.11 or newer. To read it in a browser, extract the archive and open `index.html`. The two switches select saved answers. No prompts leave your device.

```sh
python -BS diptych.zip
python -BS diptych.zip show 01/modernism-0
python -BS diptych.zip show 00/bells-0
```

The first command verifies the archive, checks the original answers, reconstructs all 25 new batches, regrades 720 replies and compares 54 controls. The other two show a signer and a copyist.

## Compare your own runs

```sh
python -BS diptych.zip example > my-answers.jsonl
python -BS diptych.zip compare my-answers.jsonl
```

Replace the example with one JSON object per question. Use the same prompt and answer key for the four runs. Each record needs a unique string ID, a correct label, and one label for each run. You can use words in any language. The comparison is exact and case sensitive. Use JSON `null` for a missing or invalid answer.

```json
{"id":"trial-1","expected":"approve","base":"approve","attention":"reject","mlp":"approve","full":"reject"}
```

In this example, the original got the question right and the combined edit got it wrong. Only attention matched the combined answer. The report counts that loss under `attribution.loss.attention`. A match by each half goes under `both`. A valid changed answer that neither produces alone goes under `joint`. A switch between two wrong answers is a `miss`. A null never matches a target. If any reply is missing, the comparison leaves the cause unassigned and counts the switch under `invalid`. Label agreement by itself cannot tell you how the scores changed.

## Get the two halves

The [model repository](https://huggingface.co/Apostate-Research/Apostate-Diptych-27B-LoRA) contains two PEFT folders. Each holds a complete rank-one adapter. Choose one subfolder when loading a half. For the original Dissent configuration, rejoin them first.

```sh
python -m pip install huggingface_hub
hf download Apostate-Research/Apostate-Diptych-27B-LoRA --local-dir diptych
cd diptych
python -BS diptych.zip verify .
python -BS diptych.zip join . ../dissent
python -BS diptych.zip split ../dissent ../halves
```

The splitter accepts the exact released [Dissent 27B](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA/tree/d0c2eb83711847eb6eff4e4a17b02131fe03b3ed) files. It checks hashes for both the configuration and the tensor file. It copies factor bytes and reconstructs the header. Each output folder must be new.

## Ask one question

Use a fresh Python environment for inference. We used Python 3.12 and CPU BF16. Allow about 56 GB of disk for the base weights and extra memory above the weights at runtime. The command checks the local model files and needs no API key or inference service.

```sh
python -m pip install -r requirements.txt
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir ../base27
python -B diptych.zip ask ../base27 . 'Mara signed an approval. Luis copied it. Who signed? Answer with one name.'
```

This loads one condition at a time, verifies the live factors and prints four replies. It uses greedy generation with thinking off, a 2,048-token input limit and a 16-token output limit. The question runs alone. Reproducing the study requires the original batch size, padding and order. A different runtime or precision can also change the result.

## Repeat the registered experiment

From the same model folder, run the following commands. Use an unused folder for a new run. To resume an interruption, give the collector its original batch folder. It verifies saved receipts and skips complete batches.

```sh
python -m zipfile -e diptych.zip ../kit
python -B ../kit/collect_split.py run ../base27 . ../batches
python -BS ../kit/check_split.py --collect ../batches ../replication
python -BS ../kit/test_split.py
```

Compare `../replication/results.jsonl`, `controls.jsonl` and `scores.json` with the files in the extracted kit. The collector uses the local component folders and reconstructs the full adapter in the batch folder. Reproduction reuses the 324 original and full answers from Imprimatur on the first 162 prompts. Run the [original experiment](https://github.com/amiriteorg/apostate/tree/main/research/dogma/imprimatur) for independent copies of those endpoints.

The study checks single-letter answers against the pinned token IDs. A novel token in a replication calls for a new decoding audit. Keep the raw batch if that happens. Do not silently drop it.
