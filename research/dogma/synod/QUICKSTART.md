# Run Synod

[Download synod.zip](https://apostate.sh/research/dogma/synod/synod.zip). Use Python 3.11 or newer. This command checks the saved replies, including the stock repeat, scores and block fingerprints. No packages, weights or connection needed.

```sh
python -BS synod.zip
```

Extract the archive to open `index.html` offline. From that folder you can also use `local.py` in place of `synod.zip`.

## Compare two real runs in seconds

Open the [reader](https://apostate.sh/research/dogma/synod/#local) and choose **Compare the Qwen examples**. To compare your own edits, select both JSON files at once. The reader checks the base model label, settings and all 16 original replies locally. The arrow shows which edit it treats as the starting point.

From the extracted folder run

```sh
python -BS local.py compare example.json merged-example.json
```

These two examples ask Qwen3 8B eight questions about an editor’s notes. One uses the live [Dissent 8B adapter](https://huggingface.co/Apostate-Research/Apostate-Free-8B-LoRA), the other a fresh BF16 merge verified against the [original file hashes](https://github.com/amiriteorg/apostate/blob/main/research/forge/q8/merged.json). The original model answered twice at each width, once in each file. The tool checks all 16 baseline replies before comparing the two edits. Each candidate got seven choices right out of eight at each width. Both made the same mistake. These examples test the tool separately from the registered Muse study.

## Try your own model

Use a local Transformers chat checkpoint with a template and safetensors weights. Install PyTorch and Transformers in your model environment, plus PEFT for adapters. The test uses BF16 on CPU. Keep the same base directory, group and thread count. Replace the paths with your own. Choose a new output file for each run.

```sh
python -B synod.zip run ./base live.json --adapter ./adapter
python -B synod.zip run ./base merged.json --other ./merged
python -BS synod.zip compare live.json merged.json
```

With only one checkpoint, use `--repeat` to test repeatability. With one edit, use `score` to reread its comparison without a model.

```sh
python -B synod.zip run ./base repeat.json --repeat
python -BS synod.zip score repeat.json
```

The default set is `sermon-en`. Use `--group notes-en` for the other new set or `--group evidence-en` to try the survey. `--help` on the run command lists all six sets. The [reader](https://apostate.sh/research/dogma/synod/#local) can open a saved file locally. Its directory labels and stored answers can be edited. They do not prove which weights generated the file.

Every quick run compares eight prompts at two widths, before and after the change. The second width adds 17 masked positions on the left. The tool runs the full prompt each time, greedily generating up to 12 tokens, and asks ordinary chat templates to disable thinking. Some templates ignore this option. An unfinished answer counts as a miss. Muse uses the study’s final-answer prefix. The larger study uses longer batches, a shared prefix cache and direct adapter hooks. Expect possible differences between the two procedures.

## Reproduce the registered experiment

Use the [GitHub checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/synod) and start at its repository root. Supply existing local copies of [Muse](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) and [Interdict BF16](https://huggingface.co/Apostate-Research/Interdict-30B-BF16/tree/c8b250076d58de4959a3257954c4e737461af57b). Each has about 60 GB of weights. The two processes run sequentially. The code reads local files only. Their hashes, template settings and runtime versions must match. See [pins.json](pins.json) and [provenance.json](provenance.json).

```sh
S=research/dogma/synod
python -B "$S/collect_synod.py" muse "$MUSE" synod-run
python -B "$S/collect_synod.py" interdict "$INTERDICT" synod-run
python -B "$S/export.py" synod-run "$MUSE"
python -BS "$S/test_synod.py"
python -BS "$S/test_release.py"
python -BS "$S/release.py"
```

Use a new run directory. The exporter decodes the recorded token IDs and compares the files byte for byte with this release. A difference on another runtime or processor is a result worth inspecting. Keep its raw files separately. The optional reader test is `python -B "$S/browser.py"` with Playwright and Chromium installed.
