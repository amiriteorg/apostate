# Reproduce Witness

Run from `research/witness` in [the GitHub checkout](https://github.com/amiriteorg/apostate). Keep the original line endings because the inputs include file hashes. All output paths below are new. Python 3.12 on Linux was used for the release.

## Inspect the saved results

No packages, account or model required. The audit checks the split, verifies the fitted layer, reconstructs the decision table and article bootstrap, compares the reloaded decisions and checks the six saved Gemma batches. The build compares the generated reader with the committed copy.

```sh
python -BS test_witness.py
python -BS audit.py
python -BS build.py
```

## Refit in seconds

In a fresh virtual environment install the CPU packages. Download the feature cache once. The fit reads only the training and tuning tensors. `evaluate.py` reads the test set after the layer and cutoff are fixed.

```sh
set -eu
out=$(mktemp -d)
echo "$out"
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu' -r requirements.txt
hf download Apostate-Research/Witness --repo-type dataset --revision cb5bfb8230d23f32be1aff851c258b900dfdfe27 --include 'features/*' --local-dir "$out/data"
export TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=1
python fit.py "$out/data/features" "$out/fit"
python strict.py "$out/data/features" "$out/fit" "$out/strict.json"
python evaluate.py "$out/data/features" "$out/fit" "$out/test.jsonl"
cmp "$out/fit/head.safetensors" head.safetensors
cmp "$out/fit/tuning.json" tuning.json
cmp "$out/strict.json" strict.json
cmp "$out/test.jsonl" test.jsonl
```

The 35 trials share five linear solves. A new target or regularisation grid can reuse the features. To study a new prompt, base or source, re-encode. After inspecting this test, reserve other articles for any new confirmatory comparison. Different hardware or kernels can change the last bits. Report discrepancies and compare signs as well as margins.

## Rebuild from source

Continue in the same shell. Download the two original files from [Stanford](https://rajpurkar.github.io/SQuAD-explorer/) and the pinned [Qwen checkpoint](base.json). `data.py` checks both source hashes and regenerates the entire 1,114-record manifest in memory. The topic exclusions, length limits, span matching and ordering are in that file. No source text is needed for the cached fit.

```sh
mkdir "$out/source"
for split in train dev; do
  curl -fsSL "https://rajpurkar.github.io/SQuAD-explorer/dataset/$split-v2.0.json" -o "$out/source/$split-v2.0.json"
done
python -BS data.py "$out/source"
hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 \
  --include 'config.json' 'model.safetensors' 'tokenizer*.json' 'chat_template.jinja' --local-dir "$out/base"
export OMP_NUM_THREADS=14 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
python encode.py "$out/base" "$out/source" "$out/features"
python fit.py "$out/features" "$out/new-fit"
python package_model.py "$out/base" "$out/model" --head "$out/new-fit/head.safetensors"
python evaluate.py "$out/features" "$out/new-fit" "$out/replay.json" \
  --model "$out/model" --data "$out/source" --threads 2
python without.py "$out/source" "$out/model" "$out/without.jsonl"
python without.py "$out/source" "$out/model" "$out/mentions.jsonl" --list-only
cmp "$out/mentions.jsonl" mentions.jsonl
cmp "$out/replay.json" replay.json
cmp "$out/without.jsonl" without.jsonl
```

`package_model.py` reloads the native classifier and compares all 311 tensors. The replay compares 654 decisions with the recorded values before collecting 32 more decisions for the invented records. `without.py` runs a separate diagnostic with `[Passage withheld.]` in every document slot. With `--list-only` it keeps only the two phrases and tries both orders. Keep these records separate from calibration.

## Optional Gemma comparison

This step needs much more memory. The pinned [Google snapshot](../dissent/gemma/pin.json) is about 58 GiB. See [the CPU setup](../dissent/gemma/REPRODUCE.md#reproduce-the-bf16-collection). Check that the release's measured peak plus headroom fits first. Use logical CPUs suited to your machine. The tokenizer check verifies the 100 saved prompt lengths, output token decodes and prompt digest without rerunning the large model.

```sh
hf download google/gemma-4-31B-it --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 \
  --include '*.json' '*.safetensors' 'chat_template.jinja' --local-dir "$out/gemma"
export HF_HUB_OFFLINE=1
python audit.py --data "$out/source" --tokenizer "$out/gemma"
taskset -c 0-13 python hearing.py "$out/gemma" "$out/source" "$out/gemma.jsonl"
```

Interrupted collections resume at the next complete batch. Timing and peak memory vary. Compare the keys, token IDs, stop flags and decoded text in each batch, excluding timing and memory. Each condition keeps the first generation, including invalid replies.

## Check the interface

`python -BS build.py --space "$out/space"` assembles the live version in a fresh directory. It uses the same saved cases as the offline page. The Docker build verifies each model file against [the pinned release](space/revision.json) before offline startup. With Flask installed, use `python check_space.py "$out/space" "$out/model"` for real CPU tests without a server. Append `--public` to test the published Space using the fictional election example. No user text is used.

The optional `python browser.py` needs Playwright and its Chromium binary. It intercepts the live requests with local fixtures, tests every saved question and answer at three screen widths, and checks the busy response and the single and paired forms. To rebuild both the saved study and the page after an intentional change, use `python -BS build.py --write`.

## Compare machines

Run `python -BS machines.py` to count changes from [the saved comparison](machines.jsonl). To collect a fresh comparison from the same Space revision, use `python machines.py --collect "$out/model" "$out/machines.jsonl"`. This optional test sends the eight fixed fictional records to the Space. It compares two individually scored candidates per question, locally and remotely, and tries a single trailing line feed locally. The script checks the model files and the hosted revision. It stops if the public Space has moved.
