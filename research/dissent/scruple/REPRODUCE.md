# Rebuild Scruple

## Start with the small file

[Get scruple.zip](https://apostate.sh/research/dissent/scruple/scruple.zip). Leave it zipped. Python 3.11 or later can run these commands without a network or additional packages.

```sh
python -BS scruple.zip --changes --export my-edit
python -BS scruple.zip --list
python -BS scruple.zip --exclude stamp --scale 0.25 --export my-variant
```

Use new output directories. The first command fits the row, checks the three output files against their published digests and scores the cached test. The next command lists the 84 training examples. The last drops the envelope example and changes the strength. That makes a new experiment. Choose new cases for any claim about your variant. Strength zero lets you check the unedited baseline.

[refit.py](refit.py) implements the fit independently of PyTorch. It solves an 84 by 84 system by Cholesky factorisation. The archive contains the 84 training and 84 test inputs to the output layer in BF16. The published scale was fixed on separate validation data. No model or prompt is fetched. The portable scorer uses a double-precision dot product rounded to float32 before updating the BF16 score. The official replay uses float32 matrix operations. The kit checks all 84 default decisions. A custom edit very near a tie may round differently at inference time.

The command writes `adapter_config.json`, `adapter_model.safetensors` and `row.safetensors`. The two weight files represent the same change. A PEFT loader needs the configuration and the full adapter. The compact vector is for inspection or a custom runtime. Avoid applying both.

## Use new text

See [the model card](https://huggingface.co/Apostate-Research/Scruple-27B). Set `QWEN` to a directory with room for about 56 GB and use the exact revision below. For our run we used Python 3.12 on Linux, PyTorch 2.16.0+cpu and the [pinned packages](../../forge/requirements.txt). Reserve headroom above the observed [resident memory](scores.json). Run the large jobs one at a time.

```sh
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir "$QWEN"
```

From `research/dissent/scruple` in a checkout, put a short passage in `record.txt` and choose two candidates. This compares the two first choices on the same prefix. Omit `--hint` to leave out the reader’s assertion.

```sh
python ask.py "$QWEN" record.txt "Who read the weather?" Nora Sal --hint A
python ask.py "$QWEN" record.txt "Who read the weather?" Nora Sal --adapter my-variant
```

The script checks file hashes and runs locally. It reads the unmodified scores at the input to the adapter branch, before the row update. Keep inputs under 512 tokens including the template.

## Check the research files

The first two commands use the standard library. The third uses the pinned Python environment to refit from the full cached tensor, reselect the strength and replay all comparisons. It does not need the base model. The fourth uses Playwright and its installed Chromium browser to check the reader from an offline file.

```sh
python -BS test_scruple.py
python -BS build.py
python freeze.py
python browser.py
```

## Recollect from the checkpoint

Use a fresh output directory. Set CPU affinity to your hardware. We used logical CPUs 0 through 13 for full-model calls.

```sh
set -eu
out=$(mktemp -d)
echo "$out"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
export OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
taskset -c 0-13 python collect.py "$QWEN" "$out/run"
python fit.py "$out/run" "$out/adapter"
python freeze.py --collect "$out/run" "$out/archive" --adapter "$out/adapter"
taskset -c 0-13 python peft_check.py "$QWEN" "$out/adapter" "$out/run" "$out/archive/head.json"
taskset -c 0-13 python live.py "$QWEN" "$out/adapter" "$out/run" "$out/archive/live.json"
cp -R "$out/adapter" "$out/archive/adapter"
python -BS -c 'from pathlib import Path; import json,report,sys; print(json.dumps(report.analyze(Path(sys.argv[1]))[0],indent=2))' "$out/archive"
```

Only the collector resumes. Restart it with the same arguments after an interruption. Each complete batch has a list of input keys and a feature file with a digest. A mismatch fails closed. The fit reads just the first nine batches, even when later batches are present.

The output-layer replay reads the pinned head matrix and reloads the PEFT weights. It checks every vocabulary score at all 276 cached positions. The separate live check runs the first twelve new prompts and all twelve new controls through the whole model twice, with the adapter enabled and disabled. It also checks the single-passage interface on the old kitchen case. New runtime versions, kernels, hardware or batch shapes can change near ties. Keep independent runs separate.

[Protocol](PROTOCOL.md) · [File hashes](checksums.json) · [Dataset](https://huggingface.co/datasets/Apostate-Research/Scruple)
