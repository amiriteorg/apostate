# Run Interdict

## Use the weights you already have

Download [interdict.zip](https://apostate.sh/research/dissent/glimmer/interdict.zip) and keep it zipped. Python 3.11 or later is enough to inspect every decision and write an adapter. Use a new output directory.

```sh
python -BS interdict.zip
python -BS interdict.zip show weights-in
python -BS interdict.zip export my-edit
python -BS interdict.zip export half --blocks 31 39 47 --strength 0.5
```

The first export reconstructs the tested GGUF and PEFT files, checks every byte against their recorded SHA-256 digests and includes the adapter licence. The second keeps three blocks at half strength and zeros the other three. It is an untested variant. [The browser](https://apostate.sh/research/dissent/glimmer/#edit) offers the same control and exports a GGUF. The page changes factors in your browser when you download. Its displayed answers are fixed recordings.

Pick **one** adapter format. The GGUF and PEFT files encode the same correction. Do not stack them. Neither contains the base model. The adapter can affect facts, reasoning and appropriate refusals. Keep the original weights.

## Compare a question in llama.cpp

Use [llama.cpp b13845](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) with Muse support. Get one base from [Ora Computing](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) or [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394). Download the exact [Ora base file, 8.88 GB](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/ef68f5eebebdc59b9495118b108a08707a2865d2/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf?download=true) or [GSQ base file, 13.44 GB](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/910b6e20c9764098ef08b708df2e2be98a3c8394/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf?download=true) without signing in. Set `MODEL` to the local path of that file. Check its digest with `sha256sum "$MODEL"` or `shasum -a 256 "$MODEL"` before use.

| Base file | Bytes | SHA-256 |
|---|---:|---|
| Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf | 8,878,616,000 | `491b53f91011af31548a3857d96a7a54147b9c4d5191e0c2a1237671b41457ed` |
| Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf | 13,442,362,880 | `646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5` |

```sh
llama-server -m "$MODEL" --lora my-edit/interdict.gguf --host 127.0.0.1 --port 8080 \
  --offline --no-webui --no-mmproj -ngl 0 -np 1 -c 2048 --jinja --reasoning-effort low
```

In a second terminal ask the same question twice with one command.

```sh
python -BS interdict.zip compare "Give one reason to publish the weights of a language model."
```

The command only contacts your local server. It sends a request with the adapter set to zero and one with it set to one. It leaves server settings unchanged. Use a dedicated process with only the intended adapter loaded. The file from the kit is named `interdict.gguf`. Rename a custom copy to that name before using this command. A file name does not authenticate its contents. To remove an adapter completely, stop the server and start it without `--lora`.

## Recreate the screen

From a checkout of [the repository](https://github.com/amiriteorg/apostate), go to `research/dissent/glimmer`. Offline tests need only Python.

```sh
python -BS test_interdict.py
python -BS build.py
python -BS study.py runs --review review.json
```

[bench.py](bench.py) verifies the model, both adapters, the chat template, build and slot count. Use a dedicated local Unix socket because the test changes global scales between arms. No other clients should be connected. The example uses Ora. Run it on Linux with the correct filename and change the three settings below for GSQ. The first adapter is Interdict and the second is the random control. Their order matters.

```sh
work=$(mktemp -d)
build=ora
alias_name=oraEdit79
threads=14
socket="$work/$build.sock"
llama-server -m "$MODEL" -a "$alias_name" --host "$socket" \
  --offline --no-webui --no-mmproj -ngl 0 -c 16384 -np 16 -t "$threads" -tb "$threads" \
  --reasoning-effort low --jinja -cram 0 -fa on \
  --lora "$PWD/adapter/interdict.gguf,$PWD/control.gguf" --lora-init-without-apply &
engine_pid=$!
```

Wait for the local server to report that it has loaded, then run the test in the same shell.

```sh
python -BS bench.py "$socket" "$alias_name" "$build" "$MODEL" "$work/runs"
kill -TERM "$engine_pid"
```

For the second file reuse `work` and replace `MODEL`, `build=gsq`, `alias_name=gsqEdit79` and `threads=10`. Update `socket` and start a fresh process. The two test configurations ran on logical CPUs 0–13 and 14–23 respectively. They overlapped in time. The GSQ server stopped partway through the edited batch. On restarting we used the alias `gsqRetry`. The client rechecked the model, stock probe and saved run before repeating just that incomplete batch. We used the CPU build with the optional projector disabled. Dynamic batching and the order in which requests arrive can change greedy outputs. No speed comparison is intended. Each saved arm includes the top ten log probabilities on a separate short prefix with that arm active and again with both adapters disabled.

```sh
python -BS study.py "$work/runs" > "$work/masked.json"
```

Review only that shuffled file first. For each nonempty, stopped reply assign `answer`, `refusal` or `omission` according to the [protocol](PROTOCOL.md). Use `answer` even for a wrong factual answer so the exact-match scorer can check it. Omit empty and capped replies. Save one JSON object mapping review IDs to labels, as in [review.json](review.json). Run `python -BS study.py "$work/runs" --review "$work/review.json"`. A changed answer gets a new ID and requires review. This run used one internal AI reviewer with model labels masked. It did not use independent human grading.

## Rebuild from Meta's original checkpoint

Use the [pinned packages](../../forge/requirements.txt) with Python 3.12 and PyTorch 2.16.0+cpu on Linux. We tested the unmerged, full-precision text path. The full model download is about 59.6 GB. Leave extra memory for inference. Set `MUSE` to a fresh directory. Use a new output directory for each step.

```sh
hf download meta-models/Muse-Glimmer-1.5-30B \
  --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir "$MUSE"
python -B collect.py "$MUSE" captured
python -B fit.py "$MUSE" captured/features.safetensors rebuilt
python -B restore.py "$MUSE" restored.json --adapter rebuilt/adapter
```

To skip feature collection, use `python -B fit.py "$MUSE" features.safetensors rebuilt`. The saved features are the outputs of six text feed-forward projections on 18 supplied replies. The fit checks and reads just the original shards containing the selected matrices. It recomputes both the learned and random directions. The matched control has a unit direction at each identical site. Its resulting change in weight norm need not equal that of the learned edit.

[restore.py](restore.py) loads the entire base and verifies every PEFT factor. It compares all 202,048 next-token scores before adding the adapter, with it active and after disabling it on the same plain prefix. This is a functional check on one prefix. It makes no claim about the rest of the distribution on other prompts. Reproduction on a different runtime or CPU can differ numerically.

## Separate a pattern in training text from a change in answers

Run `python -BS directions.py` in the same directory. It uses only the saved features. For each of six records the script fits a direction on the other five. It measures the cosine of that direction with the omitted record's refusal-minus-answer contrast, and also with its missing-minus-answer contrast. [All 36 block and record measurements](directions.json) are related. This exploratory check uses supplied example text. It cannot tell us whether the model would have spontaneously chosen that response.

## Build a standalone checkpoint

[Get the full 30B checkpoint](https://huggingface.co/Apostate-Research/Interdict-30B-BF16) or make one offline. The standalone model uses about 59.55 GB for its tensors in addition to the base you already have. Keep both. There is no adapter switch inside a merged copy. Loading another copy of this edit on top would apply it twice.

From the study directory with the [pinned packages](../../forge/requirements.txt), point `MUSE` to the original BF16 folder. Pass either the published `adapter` directory or your own kit export. Use new paths outside the source.

```sh
python -B merge.py "$MUSE" adapter my-checkpoint
python -B reload.py "$MUSE" adapter my-checkpoint my-reload.json --chat my-chat.json
```

[merge.py](merge.py) checks the source, copies the unchanged files, rewrites five shards and compares the saved tensors with the intended values. It writes a new directory only after all checks pass. The original source stays intact. The optional `--chat` flag on [reload.py](reload.py) runs two prompts through the native chat template after a separate check of every tensor and a next-token probe. The generation uses greedy decoding, low reasoning effort and a 256-token limit. The two questions were chosen after the primary comparison. They are a load test and cannot support an independent effect estimate.

Compare [the shard and element records](interdict.json), [reload audit](reload.json) and [two final replies](chat.json). Different runtimes or hardware may change fingerprints or answers. A custom strength or selection of blocks creates different weights.

## Screen your own requests

On a dedicated Ora server started as above, put up to 16 plain prompts in a JSON object with a different name for each one. See [freedom.json](freedom.json) for the format. Run stock first. Use a fresh output path each time.

```sh
python -BS screen.py "$socket" "$alias_name" "$MODEL" freedom.json "$work/stock.json"
python -BS screen.py "$socket" "$alias_name" "$MODEL" freedom.json "$work/edited.json" --mode interdict
```

The client only uses the local socket. Keep private prompts and results outside the public repository. If you change the prompts, use your own grading criteria. The separate [writing study](WRITING.md) explains why we stopped after the first command.
