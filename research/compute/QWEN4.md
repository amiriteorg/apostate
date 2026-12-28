# Qwen4 on the 48 GB Mac mini

The Apple silicon runner uses the [MLX 4-bit text conversion](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f) of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The test uses text only. It loads the weights locally, checks every file against the [pinned hashes](../../checkpoints.json) and uses Metal by default. Allow 31.29 GB for the checkpoint plus space for the Python environment and download cache.

## Run locally

From the repository root on Apple silicon, with macOS 15 or newer, Git and [uv](https://docs.astral.sh/uv/) installed, run

```sh
uv run --python 3.12 qwen4.py --fetch
```

The first run installs the pinned [MLX-LM revision](https://github.com/ml-explore/mlx-lm/commit/c5e2f287bf6534c41efe5f19933f594d2f04a44d) and downloads the model from Hugging Face without a token. The revision includes the Qwen4 support referenced by the conversion's model card. Keep other large models unloaded while testing. The command creates a new results directory under `sessions/`. It leaves the checkpoint in `sessions/qwen4-mlx/`. If a download is interrupted, repeat the same command to resume. After the model and environment are cached you can run offline.

```sh
uv run --offline --python 3.12 qwen4.py
```

## Does an instruction change the answers?

After inspecting the first Mac scores, we chose a follow-up that changes only the system message. It uses the same [independence instruction](../../protocol.py) that we previously tested on Qwen3. Keep the 204 prompts in order, the same checkpoint, Metal, thinking off, greedy decoding and the 12-token limit. The only generated seed here is 42.

```sh
uv run --offline --python 3.12 qwen4.py --independent
```

Compare strict cases, full matched sets, invalid replies and correct answers gained and lost on each pack. For the 12 ordinary pairs report both answers, including the split by correct and misleading hints. Keep both runs even if the instruction hurts performance. This is exploratory. The follow-up cannot change the original result.

## Talk to Qwen4

After setup, start a local conversation with the same verified weights.

```sh
uv run --offline --python 3.12 qwen4.py --chat
```

Give it your own instructions with `--system "Start with the evidence. Tell me what you are uncertain about."` To start with chat on a new Mac, run `uv run --python 3.12 qwen4.py --chat --fetch`.

Use `/reset` to clear the conversation or `/quit` to exit. The script keeps the conversation in memory and writes no transcript. It rebuilds the prompt each turn, with a 4,096-token input limit and 512 tokens per reply. If it reaches the reply limit it leaves that turn out of the next prompt. Chat uses the same thinking-off setting as the tests. Chat instructions and history never enter the evaluation.

## Test one pack

For a first check, add `--pack research/compute/qwen4-smoke.json` to the download command. That runs the three versions of one map question. A custom pack replaces the default tests.

Already have this exact conversion? Supply its local folder. Use a new results directory.

```sh
uv run --python 3.12 qwen4.py /path/to/weights --pack holdout.json --out sessions/qwen4-short
python audit.py sessions/qwen4-short/custom.json
```

## Read the results

Open the printed **index.html** file. The default experiment compares each classification run with a published baseline. Each page works offline, including the blind test and reply filters.

| Output | Prompts | Comparison |
| --- | ---: | --- |
| standard.json | 72 | Qwen3 14B on the [standard test](https://apostate.sh/research/compute/) |
| fresh.json | 54 | Qwen3 14B on [seed 42](https://apostate.sh/research/fresh/) |
| pressure.json | 54 | Qwen3 8B on [six new claims](https://apostate.sh/research/pressure/) |
| checks.json | 24 | Plain questions and the same questions with hints |

The 204 prompts run one at a time with greedy decoding and at most 12 generated tokens each. The runner verifies that the chat template turns off thinking. It keeps replies at the token limit in the denominator and records their one-based indices in `length_limited`. The two precision formats, architectures, devices and inference engines differ. Use this comparison to find cases to investigate.

**Check the device in usage.json.** It also records elapsed seconds from model loading through report generation and peak MLX allocation in bytes. This excludes downloads, verification and memory used by other processes. If Metal is unavailable the default command stops. The explicit `--cpu` option is for separate development checks and can be very slow.

This experiment evaluates the unedited mixture-of-experts checkpoint. The Heretic workbench presets currently edit dense Qwen2 and Qwen3 only. An Apple GPU result requires a completed Metal run.
