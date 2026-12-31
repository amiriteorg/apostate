# Repeat Inquest 01

From `research/inquest` in the [full checkout](https://github.com/amiriteorg/apostate), use Python 3.11 or newer. The first three commands need no packages or network. Open [index.html](index.html) directly for the reader.

```sh
python -BS evidence.py
python -BS test_inquest.py
python -BS kit.py controls
```

`evidence.py` validates the frozen protocol hashes, model identifiers, order, completeness, stop conditions, recorded measurements and the disabled adapter replay. It rebuilds the expected page, scores, public test split and prompts in memory. `--build` writes those exports and fresh checksums when intentionally releasing new results. Run `uv run --with playwright python browser.py` with Chromium installed for the separate offline browser test.

## Try a model you already run

[Download inquest.zip](https://github.com/amiriteorg/apostate/raw/main/research/inquest/inquest.zip). Python 3.11+ can run this small archive directly. It contains the [prompt generator](study.py), [local client](local.py), [scorer](kit.py), protocol and license. No third-party packages are needed.

With a local model loaded, turn off thinking in your server and replace `MODEL_ID` with its exact name. Use the port for your OpenAI-compatible chat endpoint. [Ollama](https://docs.ollama.com/api/openai-compatibility) commonly uses 11434. [LM Studio](https://lmstudio.ai/docs/developer/openai-compat) shows 1234 in its examples.

```sh
python -BS inquest.zip local MODEL_ID replies.jsonl --port 11434
```

The client sends 160 individual requests to `127.0.0.1` at `/v1/chat/completions`, with temperature 0 and a six-token limit. It does not send keys, follow redirects or post scores. Choose a server and model that run locally if you want to avoid hosted inference. A local proxy may still forward traffic. For an interrupted job use the same command with `--resume`. Keep the model revision and serving settings fixed. The client checks the prompt set, port and requested name, but cannot detect a change of weights behind a name.

To inspect the code, unzip the archive. To score an existing run without contacting any model, use `python -BS inquest.zip score replies.jsonl`. A server that ignores the token cap, adds reasoning or changes the chat template can alter the results. The local client was tested against a loopback replay of the saved Gemma responses, including an interruption after seven replies. The research runs used the pinned collectors below.

## Score another model

```sh
python -BS kit.py export /tmp/inquest-input.jsonl
python -BS kit.py score /tmp/inquest-output.jsonl
```

Between the two commands, pass only the `prompt` field of each [input](prompts.jsonl) to the model. Start a new conversation for each prompt with one user message and the model’s native chat template. Generate greedily, thinking off, up to six new tokens. Record the model revision, precision, template and settings beside the replies. Report differences from this setup.

Return 160 JSON lines in any order. Each needs its original `key`, the actual `text` and a Boolean `stop`. For example, the following line describes a hypothetical natural stop.

```json
{"key":"1-original/blind","text":"A","stop":true}
```

Use `false` if generation hit the cap. The scorer removes only surrounding whitespace. It rejects missing and duplicate keys. `test.jsonl` includes the answer key. Keep it out of the model input. A complete report requires both opposing draft verdicts. The `invalid` count measures affected verdicts, so one bad blind reply affects two. The `switches` count compares valid visible selections, including a change to or from X.

## Replay Gemma 4 31B on Linux

This is the stock Google QAT text file. It cannot test speech or a full-precision edit. We used the [b13845 Ubuntu x64 CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) of llama.cpp. Its archive SHA-256 was `b23d74993c4350a82c9b9923339d454c9fa0d7013377c8fc67886dfa5fcd1f7c`. Place `llama-server` on PATH with its companion libraries. Confirm your available RAM before loading. [Estimate capacity](capacity.py) with `python -BS capacity.py --runs 1`. Estimates apply only to comparable short calls on this CPU. Use `--hours` to change the proposed eight-hour window and `--available-gib` to supply a memory estimate. Exit codes are 0 for fits, 1 for unknown RAM and 2 for a shortfall or invalid arguments.

Set `MODEL_DIR` to a directory for the 17.65 GB [original file](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf/tree/59dde24573e7e61570dba08b18a2e1fe246955ed). The commands never send prompts to the Hub. Downloading the file uses the Hugging Face CLI.

```sh
set -eu
: "${MODEL_DIR:?Set MODEL_DIR to the local model directory}"
file=gemma-4-31B_q4_0-it.gguf
hf download google/gemma-4-31B-it-qat-q4_0-gguf "$file" \
  --revision 59dde24573e7e61570dba08b18a2e1fe246955ed --local-dir "$MODEL_DIR"
echo "179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b  $MODEL_DIR/$file" | sha256sum -c -
out=$(mktemp -d)
echo "Run directory $out"
taskset -c 0-13 llama-server -m "$MODEL_DIR/$file" -a gemma-inquest \
  --host "$out/engine.sock" --offline --no-webui --no-mmproj -ngl 0 \
  -c 2048 -np 1 -t 14 -tb 14 --reasoning off --jinja -cram 0 -fa on
```

In a second terminal in this directory, set `out` to the printed path. Use the same socket only for this study. The collector checks the build and alias. The file verification above binds the actual model to that alias. Timing can vary with prefix reuse, warm-up, processor topology and other workloads.

```sh
python -BS gemma.py "$out/engine.sock" "$out/gemma.json"
python -BS -c 'import json,sys,study; print(study.score(json.load(open(sys.argv[1]))["rows"])[0])' "$out/gemma.json"
```

Stop your own inference process with Ctrl-C when finished. No hosted inference or access token is required for scoring.

## Repeat the separate cache check

Use a fresh output directory and a fresh engine with the same command as above. Add `--swa-full` and note the process ID of that instance of `llama-server`. Use the new `out` and set `engine_pid` to that ID. Do not warm it up manually. This command repeats the warm-up and the first 20 prompts. It reads peak memory from Linux and compares those replies with the published baseline.

```sh
python -BS timing.py --socket "$out/engine.sock" --pid "$engine_pid" --file "$out/swa.jsonl"
```

With no arguments, `python -BS timing.py` checks the saved [timing experiment](CACHE.md) offline. For the [160-call replay](CACHE-REPLAY.md), start another fresh engine with the same flag, set the new directory and PID, and add `--full` with a new file.

```sh
python -BS timing.py --full --socket "$out/engine.sock" --pid "$engine_pid" --file "$out/swa-full.jsonl"
```

To audit the published full run offline, use `python -BS timing.py --full`. Timing rows never enter the primary score. The optional `python -BS capacity.py --full-cache` estimate uses the measured full run only when both time windows, all stop flags and replies, and the memory check pass.

## Replay Qwen3 and Dissent 8B

Use the [pinned packages](../forge/requirements.txt) and local [Qwen3 8B snapshot](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). The loader checks the [original files](../forge/pins.json) and [edit](../forge/q8/fit.json). Set `QWEN_DIR` to the checkpoint directory.

```sh
out=$(mktemp -d)
echo "Run directory $out"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=14 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 \
  taskset -c 0-13 python qwen.py "$QWEN_DIR" "$out"
```

The Qwen run uses BF16 and 20 prompts in each batch. First collect the original, then attach the saved Dissent adapter and finally disable it on the same loaded model. A failed restoration check exits with an error. For either collector an interruption leaves JSONL checkpoints. Resume using the same output arguments and unchanged model and runtime. Truncated JSON or an unexpected key order stops a resume. Validate completed runs before using them. Keep independent replications in separate directories.

## Check the answer labels

`python -BS labels.py` scores the separate [wording experiment](LABELS.md). The first line of [labels.jsonl](labels.jsonl) records the model revision and source hashes. Each following line contains one batch in the order returned by `tasks(name)` in [labels.py](labels.py). To print all prompts and correct Y, N or X verdicts, run the following command. The raw letter mapping for each batch is in `CODES`, ordered by true, false and unknown.

```sh
python -BS -c 'import labels,json; print(json.dumps({n:list(labels.tasks(n)) for n in labels.CODES},indent=2))'
```

To collect the five batches on stock Qwen, use the same local setup as above with a new output file. This short follow-up requires a fresh run if interrupted. Its 100 calls are separate from the main study.

```sh
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=14 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 \
  taskset -c 0-13 python labels.py --model "$QWEN_DIR" --file "$out/labels.jsonl"
```
