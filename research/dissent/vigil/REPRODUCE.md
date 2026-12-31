# Run Vigil

## One file, no packages

Download [vigil.zip](https://apostate.sh/research/dissent/vigil/vigil.zip) and leave it zipped. Use Python 3.11 or later. These commands run offline without a model.

```sh
python -BS vigil.zip
python -BS vigil.zip changes
python -BS vigil.zip adapters weights
python -BS vigil.zip export prompts.jsonl
```

The first command checks the saved greedy paths and recomputes the scores. The second prints changed replies and their scoring labels. The third rebuilds both rank-one PEFT adapters in a new directory from the same saved vector. This reproduces the release files. To refit the vector from training examples see [Scruple](../scruple/REPRODUCE.md). The last command exports 64 prompts without answers, which you can use with another runtime.

## Try your own model

If you already run a chat endpoint at `127.0.0.1` with `POST /v1/chat/completions`, replace MODEL with its model ID and 8080 with its port. The client makes 64 calls at temperature zero with a 16-token limit. Disable thinking on your server where applicable. A local endpoint may itself forward requests. Check how it handles your text before using personal data.

```sh
python -BS vigil.zip local MODEL mine.jsonl --port 8080
python -BS vigil.zip score mine.jsonl --changes
python -BS vigil.zip ask MODEL record.txt "Who directed the play?" --port 8080
```

Use new files. To resume an interrupted model run, add `--resume` to the first command. The collector checks the model ID, port, prompt digest and completed keys. The third command asks the same question twice on a passage from a UTF-8 file. Both calls go to your local endpoint. The kit never starts a server.

To score output from another runtime supply one JSON object per line. Copy `key` exactly from the export. Include `text` as a string and `stop` as a boolean. Use `false` for a length limit. A missing, extra or repeated key fails verification. If you include `model`, `port`, `revision` or the `questions` digest, keep each field consistent across the file. The optional digest must match the export.

```json
{"key":"56dde0379a695914005b9637/UNKNOWN","text":"9th century","stop":true}
```

[Example replies](example.jsonl) · [Reader](https://apostate.sh/research/dissent/vigil/). Open **Compare your local model** and load your file to compare it with the published replies. Or run `python -BS vigil.zip score mine.jsonl --against before.jsonl`. Scores require a complete reply. A mismatch can be a paraphrase or a different answer. Inspect the text.

## Run Qwen on a new passage

From this directory use Python 3.12 with the [pinned packages](../../forge/requirements.txt). We used Linux, PyTorch 2.16.0+cpu, Transformers 5.27.1 and PEFT 0.22.0. Allow about 56 GB for the base files and memory above the [measured resident set](scores.json). Set `QWEN` to a local destination, then download the pinned snapshot once.

```sh
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir "$QWEN"
printf '%s\n' 'Mina wrote the play and Jo directed it. The script is missing. A programme from the opening credits Mina as the playwright and Jo as director.' > record.txt
python answer.py "$QWEN" record.txt "Who directed the play?"
```

The script checks file hashes, loads Vigil and generates with the adapter off and on. Both wordings returned Jo in all four slots here. A fresh question is a functional check. It does not contribute to the study scores.

## Reproduce the full study

In a checkout, run these from `research/dissent/vigil`. The first block checks the packaged answers and retargeting with the standard library. The optional browser test needs Playwright and its installed Chromium browser.

```sh
python -BS transfer.py
python -BS test_vigil.py
python -BS build.py
python browser.py
```

To regenerate from the original dataset and checkpoint, use the [Stanford development split](https://rajpurkar.github.io/SQuAD-explorer/) and a fresh directory. Adjust CPU affinity if needed.

```sh
set -eu
out=$(mktemp -d)
echo "$out"
curl -fsSL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -o "$out/dev-v2.0.json"
python -BS sample.py "$out/dev-v2.0.json"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
export OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
taskset -c 0-13 python generate.py "$QWEN" "$out/run.jsonl"
python replay.py "$out" --tokenizer "$QWEN"
```

The generator resumes an incomplete run when the header, output order and last newline match. Do not run two writers on one log. An existing complete log causes it to exit. To force both adapters to generate all answers directly, run `generate.py` with `--full` and a second new path. Keep that run separate. Timings and peak memory vary. Hardware, batching, floating-point kernels and token limits can affect near ties.

## Reproduce the small-model controls

Set `SMOL` to another local destination. The initial comparison and the [later capitalisation experiment](CASE.md) use distinct output files.

```sh
HF_HUB_OFFLINE=0 hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --revision 31b70e2e869a7173562077fd711b654946d38674 --local-dir "$SMOL"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
taskset -c 14-15 python example.py --collect "$SMOL" "$out/example.jsonl"
taskset -c 14-15 python casecheck.py --collect "$SMOL" "$out/casecheck.jsonl"
```

[Protocol](PROTOCOL.md) · [Hashes](checksums.json) · [Attribution](NOTICE.md)
