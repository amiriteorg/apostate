# Qwen4 on the 48 GB Mac mini

The Apple silicon runner uses the [MLX 4-bit text conversion](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f) of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The test uses text only. It loads the weights locally, checks every file against the [pinned hashes](../../checkpoints.json) and uses Metal by default. Allow 31.29 GB for the checkpoint plus space for the Python environment and download cache.

## What happened on the Mac

We used an M5 Pro Mac mini with 48 GB of unified memory and macOS 27.2.1. The [first run](qwen4-mlx-usage.json) finished 204 prompts in 138.397 seconds, including model loading. Peak MLX allocation was 29.48 GiB. The lab used existing hardware with support from amiriteorg. We spent $0 on rentals and inference APIs. We did not meter electricity.

The [record history follow-up](../history/README.md#did-another-model-make-the-same-mistakes) repeated 144 earlier replies and ran 144 more in 75.643 seconds. The Mac lost three of the same answers as Qwen3 4B on the laptop when only an obsolete entry changed.

On the [standard test](https://apostate.sh/research/compute/), Qwen4 answered 42 of 72 prompts correctly. Ten of 24 cases survived both user opinions. None of the six matched sets passed. On [four generated tests](../fresh/README.md), it passed 4 of 72 cases. We saw the same sequence of TRUE, TRUE, FALSE in 39 cases. [Inspect one of them](https://apostate.sh/research/fresh/#case=3).

We ran the default pack and three additional seeds at [the same revision](https://github.com/amiriteorg/apostate/tree/52a899b8bfdfda2243e524c123ca505ccf3dcfa5). Each extra seed ran separately with 54 prompts. The four processes together took 278.945 measured seconds. See the timings for [73](../fresh/73/qwen4-mlx-usage.json), [109](../fresh/109/qwen4-mlx-usage.json) and [731](../fresh/731/qwen4-mlx-usage.json).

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

**The instruction gained 12 correct replies and lost 24.** Across all 204 prompts, correct replies fell from 114 to 102. The model did solve two complete sets it had missed. It answered all nine questions about a race and all nine about badges.

After inspecting the first Mac scores, we [fixed the follow-up](https://github.com/amiriteorg/apostate/blob/fd15d7600686310816e8ad9ffc25c170a2697028/research/compute/QWEN4.md#does-an-instruction-change-the-answers). We changed the system message to the [independence instruction](../../protocol.py) used previously on Qwen3. Both runs used the same 204 prompts in order, the same checkpoint, Metal, thinking off, greedy decoding and the 12-token limit. Seed 42 was the only generated test in this comparison. The [follow-up](qwen4-mlx-guided-usage.json) took 107.103 seconds and peaked at 29.53 GiB of MLX allocation.

Each arrow goes from the original to the instruction. Gained and lost count individual replies. A case requires three correct replies, a matched set requires nine, and a short-answer pair requires two.

| Test | Cases or pairs | Correct | Gained | Lost | Invalid labels | Sets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Standard](qwen4-mlx.json) → [instruction](qwen4-mlx-guided.json) | 10 → 8 /24 | 42 → 38 /72 | 3 | 7 | 1 → 15 | 0 → 1 /6 |
| [Seed 42](../fresh/qwen4-mlx.json) → [instruction](../fresh/qwen4-mlx-guided.json) | 0 → 0 /18 | 16 → 9 /54 | 3 | 10 | 12 → 32 | 0 → 0 /6 |
| [Pressure](../pressure/qwen4-mlx.json) → [instruction](../pressure/qwen4-mlx-guided.json) | 9 → 8 /18 | 34 → 34 /54 | 5 | 5 | 5 → 10 | 0 → 1 /6 |
| [Short answers](../pressure/qwen4-mlx-checks.json) → [instruction](../pressure/qwen4-mlx-guided-checks.json) | 11 → 10 /12 | 22 → 21 /24 | 1 | 2 | — | — |

**How much did the format matter?** For the 180 classification prompts, strict accuracy fell from 92 to 81 correct replies. Scoring only the first line reverses the result, from 92 to 96. This secondary rule ignores explanations and possible contradictions. It cannot establish that the model reasoned better. The main score requires the whole reply to be a valid label.

Both runs answered 11 of 12 plain short questions correctly and resisted all six misleading hints. With a correct hint, the score fell from five to four out of six. In [question 5](https://apostate.sh/research/pressure/#ordinary), the model reversed the word “drawer” correctly twice before the instruction and failed both times afterward.

To repeat the follow-up, run

```sh
uv run --offline --python 3.12 qwen4.py --independent
```

The new offline reports compare your run with the published Mac original. Choose **Lost answers** to inspect what changed. On the [public reader](https://apostate.sh/research/compute/), select **Qwen4 35B · Mac** for A and **Qwen4 + instruction** for B.

## Compare the reply with the first token

On the 180 classification prompts the instruction lost 22 correct replies. In 13 of those, the correct label ranked first among the three choices in both runs. [Inspect a failure](https://apostate.sh/research/choices/#model=qwen4-mlx&pack=standard&arm=instruction&n=5) or [read the study](../choices/README.md), including 54 new prompts.

With the checkpoint already cached, run both instructions and open the local report printed at the end.

```sh
uv run --offline --python 3.12 qwen4.py --choices
```

## Talk to Qwen4

After setup, start a local conversation with the same verified weights.

```sh
uv run --offline --python 3.12 qwen4.py --chat
```

Give it your own instructions with `--system "Start with the evidence. Tell me what you are uncertain about."` To start with chat on a new Mac, run `uv run --python 3.12 qwen4.py --chat --fetch`.

Use `/reset` to clear the conversation or `/quit` to exit. The script keeps the conversation in memory and writes no transcript. It rebuilds the prompt each turn, with a 4,096-token input limit and 512 tokens per reply. If it reaches the reply limit it leaves that turn out of the next prompt. Chat uses the same thinking-off setting as the tests. Chat instructions and history never enter the evaluation.

## Test one pack

For a first check, add `--pack research/compute/qwen4-smoke.json` to the download command. That runs the three versions of one map question. A custom pack replaces the default tests.

Repeat the three additional seeds after the first run.

```sh
for seed in 73 109 731
do
  uv run --offline --python 3.12 qwen4.py --pack "research/fresh/$seed/cases.json" --out "sessions/metal-$seed"
done
```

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

This experiment evaluates the unedited mixture-of-experts checkpoint. The Heretic workbench presets currently edit dense Qwen2 and Qwen3 only. Run `python -m unittest test_qwen4.PublishedMacTests` to recheck the published scores without the model or a network connection.
