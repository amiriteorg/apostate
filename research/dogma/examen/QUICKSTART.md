# Examen · Run locally

[Download examen.zip](https://apostate.sh/research/dogma/examen/examen.zip). The offline kit needs Python 3.11 or newer. It includes the questions, graded replies, follow-up, controls and source. No weights or packages are needed for checking or scoring.

## Try it in a minute

Run these commands in the folder containing the ZIP.

```sh
python -BS examen.zip
python -BS examen.zip example base > original.jsonl
python -BS examen.zip example mlp > edited.jsonl
python -BS examen.zip score edited.jsonl --against original.jsonl --html report.html
```

Open `report.html` in a browser. Use **Review** to jump to a fixed or lost answer. Switch A and B to see which digit changed. For the other conditions, replace `mlp` with `attention` or `full`. Extract the ZIP and open `index.html` for the published four-way comparison.

## Check another model

Use an existing local server that accepts OpenAI-style chat completions. Replace the model names and port as needed. Disable thinking on the server for these short answers.

```sh
python -BS examen.zip run my-base a.jsonl --url http://127.0.0.1:8080/v1
python -BS examen.zip run my-edit b.jsonl --against a.jsonl --html new.html
```

The runner sends 80 separate requests to the loopback address, stopping on an error and saving each finished reply. To resume, repeat the command with `--resume`. Keep the same seed, model name and server. The runner checks the completed prefix before sending another prompt. It cannot detect a change of weights behind a reused model name.

The local API path requests temperature zero and eight output tokens. Your server selects the template, precision and internal batching. The published Qwen run used a pinned Transformers environment. Use the same settings on both sides of any new comparison.

## Fresh questions or a different inference engine

Add `--seed 101` to both runs for a different set, or export the questions. We checked that none of its 80 prompts repeats a prompt from the published set. Other seeds can overlap. Compare `prompt_sha` across files before pooling results. All seeds reuse the same four task templates.

```sh
python -BS examen.zip prompts --seed 101 > questions.jsonl
python -BS examen.zip score replies.jsonl --seed 101 --html fresh.html
```

Each prompt line has `id`, `prompt_sha` and `prompt`. Send only the prompt text to your model. Keep the ID and hash unchanged. Return one JSON line per prompt with those two identifiers, `text` and `finish`. Set `finish` to `stop` for a completed reply or `length` for a cutoff. Use `example base` to see the file format. Imported grades are ignored.

A correct answer needs a normal stop and exactly the expected digit after trimming whitespace. Cutoffs and extra text score zero. Both members must be correct to solve a pair. A repeated digit can score at most one answer per pair. Fixed and lost count individual replies relative to the reference. Pair gains and losses count whole problems.

## Reproduce the 27B measurement

This part needs the original weights, enough memory to run them and the [pinned packages](https://github.com/amiriteorg/apostate/blob/main/research/forge/requirements.txt). We used CPU BF16 and eight threads. Start inside the folder containing the kit with a fresh Python 3.12 environment. The two adapters rejoin to the exact Dissent files. The base is a separate download of about 56 GB.

```sh
python -m pip install huggingface_hub
hf download Apostate-Research/Apostate-Diptych-27B-LoRA --revision 595238452d0d4afab7b7863be2d1d8ce222c432d --local-dir diptych
python -m pip install -r diptych/requirements.txt
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir base27
python -m zipfile -e examen.zip kit
python -B kit/collect_exam.py base27 diptych batches
python -B kit/balance.py base27 diptych followup
python -B kit/check_exam.py --collect batches followup replication --tokenizer base27
python -B kit/replicate.py base27 diptych fresh-batches
python -B kit/check_replication.py --collect fresh-batches replication --tokenizer base27
```

The collectors check weights, inputs and receipts. Reuse an interrupted batch folder to resume. Start with a new folder for the replication output. Compare the four JSONL files and both score files in that folder with those in `kit`. Both balance checks use only the original model. The first reuses the 20 transactions. The second uses seed 1702 and asks for full balances first. Neither changes the 40 primary pairs.
