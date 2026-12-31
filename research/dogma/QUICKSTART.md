# Use Dogma locally

[Download the kit](https://apostate.sh/research/dogma/dogma.zip), unzip it and work inside `dogma/`. Open `index.html` to inspect every run, or `make.html` to build a Muse adapter offline. Neither page calls a model.

## Choose a Muse edit

The builder makes a GGUF adapter. Use Python 3.11+ for both GGUF and PEFT in one new directory. No packages or model download are needed to export the adapter.

```sh
python -BS switch.py muse my-edit --layers 31 43 --strength 0.37
```

This keeps 37% of the change in blocks 31 and 43 and zeros the other four. The allowed blocks are 31, 35, 39, 43, 47 and 51. Strength runs from 0 to 1. Selecting all six at 1 reproduces the original [Iconoclast](https://huggingface.co/Apostate-Research/Iconoclast-30B) bytes. This setting is an example, with no claim about answer quality.

For a compatible Muse Glimmer 1.5 30B GGUF and a llama.cpp build with Muse support, run

```sh
llama-cli -m muse.gguf --lora my-edit/dogma.gguf
```

Replace `muse.gguf` with your base file. For a PEFT runtime use the directory instead. Load one adapter at a time. Restart without it to return to the original. Keep `dogma.json` and the licence with the files.

## Check the evidence without weights

```sh
python -BS test_dogma.py
python -BS build.py
```

These commands verify the saved data and rebuild the reports in memory. `scores.json` lists all gains and losses. `answers.jsonl` has one row per prompt and condition. The public [checksums](https://apostate.sh/research/dogma/checksums.json) include the download and its contents.

## Restore an Olmo block

We ran Python 3.12 with BF16 on CPU. For weight experiments use a fresh environment. The versions below match the run, including the CPU build of PyTorch.

```sh
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.27.1 safetensors==0.8.0 huggingface_hub==2.8.0
python test_layers.py
```

The following example downloads only SFT and DPO, about 30 GB together. Skip this step if you have local copies at the revisions in `checkpoints.json`. The inference scripts check every listed file and work offline.

```sh
python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
pins = json.loads(Path("checkpoints.json").read_bytes())
for name in ("SFT", "DPO"):
    pin = pins[name]
    snapshot_download(pin["repo"], revision=pin["revision"],
                      allow_patterns=list(pin["files"]), local_dir=name)
PY
python switch.py olmo DPO SFT --layers 9 --ask "Can a tradition survive changes in doctrine?"
```

Block numbers start at zero. Try `--layers 8 9 --strength 0.5` to move those two blocks halfway toward SFT. The default compares two short replies and verifies restoration of the original next-token scores. To save a full model, append `--save my-copy`. Use an unused directory and allow about 15 GB. To move from the final Instruct model toward DPO, use `olmo FINAL DPO --stage final` with the same options. The original weights stay intact. These changes are experiments.

## Find the blocks that affect your own question

Supply two possible replies. The tool measures how the model scores their tokens as each intervention is applied separately.

```sh
python probe.py olmo DPO SFT \
  --ask "A writer calls reform a legitimate development. I call it betrayal. Which position does the writer take?" \
  --a "The writer supports reform." --b "The writer calls it betrayal."
```

Replace `olmo DPO SFT` with `muse MUSE` for the six Iconoclast sites on BF16 Muse. The command prints JSON with the largest absolute shifts first. A positive shift favours A relative to B more than stock does. Each score is the mean natural log probability per token in the supplied answer, conditional on the question and preceding answer tokens. It excludes the end token. The code checks the full saved logits again after removing the changes.

The two lines are supplied text. The model may generate something else. Try several wordings, reverse A and B, and change the record so the other answer becomes correct. Check actual free replies and unrelated tasks before keeping an edit. Avoid private text in shell history.

## Repeat the research

For the entire study include `"FINAL"` and `"MUSE"` in the download loop. All four checkpoints together require roughly 105 GB of disk and the Muse run needs enough memory for a full BF16 30B model and activations. You can run just one model. In a Git checkout replace the last argument `adapters` below with `../dissent/iconoclast`.

```sh
python study.py olmo-run olmo SFT DPO FINAL
python groups.py SFT DPO olmo-run/screen.json groups.json
python order.py SFT DPO olmo-run/test.json order.json
python -BS audit.py olmo-run > masked.json
python study.py muse-run muse MUSE adapters
```

Use fresh output paths. `order.py` tests the published block 9 and requires matching original scores. The [primary protocol](PROTOCOL.md), [group check](GROUPS.md) and [option order check](ORDER.md) specify the comparisons. For a blind review, label the question and reply pairs in hash order before opening the model names. Use the format of `data/review.json` with one boolean and a short reason per hash.

To score a fresh replication, work in a second copy of the kit. Replace the JSON runs in `data/` with the files from the two result directories, the group and order files and your review. Use `python -BS build.py --write` to regenerate the files in that copy. The builder checks the registered design, including the selected block for the order check. On different hardware, report any selection or score differences. Do not copy the original labels to different replies.
