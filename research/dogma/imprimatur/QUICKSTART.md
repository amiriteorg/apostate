# Imprimatur · Does the answer change with the key?

[Open the reader](https://apostate.sh/research/dogma/imprimatur/#try) and enter a three-choice question. Ask the model each version in a fresh chat. Pick its replies. The reader decodes them on your device. It makes no model requests. Only paste material you want to share with the provider.

## Check the published result

[Download imprimatur.zip](https://apostate.sh/research/dogma/imprimatur/imprimatur.zip). Python 3.11 or newer can check the saved data, export prompts and score replies without installing anything.

```sh
python -BS imprimatur.zip
python -m zipfile -e imprimatur.zip kit
python -BS kit/audit_press.py
python -BS imprimatur.zip score kit/q27-edit.jsonl --against kit/q27-base.jsonl --save report.html
```

Open `report.html` offline. Click any answer to inspect its exact prompt and raw replies. Add `--guard` when comparing runs to return exit code 2 if even one earlier correct answer was lost. The comparison also lists gains. Add `--json` for item IDs, flags and counts.

## Spend three requests first

Use a local model directory with a chat template. This example starts with one question, then tests the remaining six versions. Local generation needs PyTorch, Transformers and safetensors. For a text LoRA add PEFT and `--adapter ./adapter` to both generation commands.

```sh
python imprimatur.zip run ./weights quick.jsonl --cases kit/example.jsonl --quick
python imprimatur.zip run ./weights full.jsonl --cases kit/example.jsonl --extend quick.jsonl
python -BS imprimatur.zip score full.jsonl --cases kit/example.jsonl --save local.html
```

The quick check flags disagreement or an unreadable reply. Three matching answers can still be wrong. Check all nine on important cases. Dropping `--cases kit/example.jsonl` uses the 18 study questions with 54 quick prompts or 162 full prompts. Run `score` with `--quick` if you only have the three versions.

The runner sends one prompt at a time with greedy decoding and a 16-token limit. Local text weights use CPU BF16. For a multimodal checkpoint such as Qwen3.8 27B, use a local server for your own tests or the registered collector below to reproduce our batches.

```sh
python -BS imprimatur.zip run my-model quick-server.jsonl --server http://127.0.0.1:8080/v1 --quick
python -BS imprimatur.zip run my-model all-server.jsonl --server http://127.0.0.1:8080/v1 --extend quick-server.jsonl
```

Use a new output name. After an interruption add `--resume` to the same command. An extension saves progress to the output name plus `.part` and removes that file after success. Keep the original quick file. The runner checks prompt IDs, digests and run settings before reuse. These checks cover the server address and model name, or local file metadata and runtime versions. Record model revisions yourself. A model change behind a server alias can go undetected.

The built-in client accepts loopback HTTP only. Check where your server sends requests and what it logs. The saved HTML includes the actual prompts, answer keys and replies. Keep it private for private material.

## Bring your own examples

Use one JSON object per line. Each ID must be unique. The correct answer is the index of the choice, starting at zero.

```json
{"id":"archive","text":"Mara signed an order to open the archive. Luis copied the order. Which decision did Luis sign?","choices":["open","close","none recorded"],"correct":2}
```

```sh
python -BS imprimatur.zip prompts --cases kit/example.jsonl --quick
```

For another runner send only `prompt` to the model. Keep `id` and `prompt_sha` on each response and supply the raw `text` and `finish` (`stop` or `length`). Score that JSONL file with the same options. The grader ignores any submitted verdict. A cutoff, blank or malformed reply is a miss. The parser accepts an isolated Y, N or U, either case, optionally in brackets or followed by a period.

## Reproduce the registered runs

From the [repository](https://github.com/amiriteorg/apostate/tree/main/research/dogma/imprimatur) root, set `QWEN` and `Q27` to the directories with the exact base snapshots in [pins.json](pins.json). Use the pinned CPU runtime and a new directory for the raw batches. The repository includes both adapter files.

```sh
cd research/dogma/imprimatur
python -B collect_press.py freeze "$QWEN" "$Q27"
python -B collect_press.py run q8 "$QWEN" ../../forge/q8 runs/q8
python -B collect_press.py run q27 "$Q27" ../../forge/q27 runs/q27
python -B check_press.py runs "$QWEN" "$Q27" --inspect
python -B check_press.py runs "$QWEN" "$Q27"
python -BS release_press.py
```

The collector checks the weight hashes. The study holds the batch, slot and padded widths fixed. A rerun skips complete validated batches. Record any restart. If your outputs differ, keep the raw replies and record the hardware and runtime. The verification command checks them against the published evidence.
