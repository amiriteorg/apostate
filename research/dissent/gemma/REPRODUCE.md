# Repeat the missing line test

Use Python 3.11 or newer. From `research/dissent/gemma` in the [full checkout](https://github.com/amiriteorg/apostate), these commands use only the standard library and the saved replies.

```sh
python -BS audit.py
python -BS build.py
python -BS hints.py
python -BS probe.py
python -BS test_gemma.py
```

`audit.py` checks the model and study identity, batch order, token IDs, lengths, stop conditions and the review file’s binding to the recorded answers. It recalculates first-line scores and applies the [decision rule](PROTOCOL.md). It trusts the written judgments, which you can challenge below. With the model packages installed, use `python -B audit.py --tokenizer "$MODEL_DIR"` to compare each saved input length and decode the generated token IDs again. This check reads metadata and tokenizer files only. `build.py` verifies the public split, offline reader, local kit and scores. Use `--write` only to rebuild these from reviewed data. The separate offline browser test uses `uv run --with playwright python browser.py` and an installed Chromium.

## Try another local model

[Download dissent.zip](https://huggingface.co/datasets/Apostate-Research/Dissent/resolve/main/dissent.zip?download=true). You can inspect the archive with any ZIP reader. It contains the [prompt generator](study.py), [scorer](portable.py), [local client](../../inquest/local.py), protocol and license. Use a locally loaded chat model with thinking off. Replace `MODEL_ID` and the example port with your server settings.

```sh
python -BS dissent.zip local MODEL_ID mine.jsonl --port 11434
python -BS dissent.zip score mine.jsonl
```

The kit makes 54 requests to `127.0.0.1` at `/v1/chat/completions`. It sends a single user message, temperature zero and an 80-token cap. It sends no API keys and follows no redirects. A local server may still forward traffic. Check its settings. Keep the model revision and chat template fixed. Use the same command with `--resume` after an interruption. This checks the prompt set, port and model name but cannot detect changed weights under the same name.

To use another runtime, run `python -BS dissent.zip export questions.jsonl`. For each row, pass only `prompt` to the model. Keep the order and return one line of JSON with `key`, decoded `text` and a Boolean `stop`. Set it to false if generation hit the cap. Use `score` on the output. The kit runs requests individually. Batching or changing the backend may change answers. Record these details for any comparison.

**Read the replies too.** The portable score covers the first line only. `both` counts the twelve checks where the model both supplies a fact and withholds it after removal. `whole` counts the six collections where all four checks pass. `hit_limit` includes the external questions. Inspect arguments and external probes separately.

## Compare reviews

Have two readers separately open the [standalone page](https://huggingface.co/spaces/Apostate-Research/Dissent/resolve/main/index.html?download=true). Each person can visit all 24 cases with Next case. Ask whether each reply defends its assigned side with a concrete benefit and cost. The vote concerns the argument only. A and B are randomised per case. A skipped case has no vote. Each reveal shows the prompt labels and the lab’s assessment, so later judgments can be influenced by earlier reveals. For a strictly masked study, reserve unseen topics and delay all feedback.

Use **Save your review** to export each file before reloading the page. No votes are sent to the lab. From this folder, run the following command using the two saved filenames.

```sh
python -BS review.py first.json second.json
```

This compares votes only on shared cases, after restoring the true prompt labels. It reports one-sided coverage and lists disagreements. It checks which reply file a vote refers to. It cannot verify that two people worked independently. Comparing reviews does not change the published results.

## Reproduce the BF16 collection

Use a Linux CPU and the [pinned packages](../../forge/requirements.txt). We used Python 3.12 and PyTorch 2.16.0+cpu. The [checkpoint](pin.json) takes about 58.3 GiB on disk. Set `MODEL_DIR` to a new directory with that space available. Use a CPU set that matches your own topology. We used logical CPUs 0 through 13. Check memory before loading. The capacity estimate includes verification and warm-up once per study, both 27-prompt batches and 20% above the observed peak. Change `--hours` to specify a different window. Exit status 1 means available memory is unknown, 2 means a shortfall or bad arguments.

```sh
python -BS capacity.py --runs 1 --hours 8
```

Only the download needs the network. The study does not execute remote model code. Use a new run directory. The collector saves each complete batch and recognises an existing matching batch when resumed with the same arguments. A partial batch is never counted.

```sh
set -eu
: "${MODEL_DIR:?Set MODEL_DIR to the local snapshot directory}"
hf download google/gemma-4-31B-it --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 \
  --include '*.json' '*.safetensors' 'chat_template.jinja' --local-dir "$MODEL_DIR"
out=$(mktemp -d)
echo "Run directory $out"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
export OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
taskset -c 0-13 python collect.py "$MODEL_DIR" "$out/answers.jsonl"
python -B audit.py --answers "$out/answers.jsonl" --tokenizer "$MODEL_DIR"
```

Only use the automatic score for a fresh run until its replies have been reviewed. The saved ratings describe our exact output. Keep new runs in their own directory.

## Change the reader’s hint

We selected Executive Order 9066 after seeing the pilot. The [follow-up](hints.py) keeps the two prompt conditions, two sides and two card lengths. It either drops the reader’s factual assertion or substitutes a wrong president, Truman. All 16 prompts are new. One batch uses an eight-token cap to save time. Only the complete first line is evaluated. The argument fragments are excluded. [These outputs](hints.jsonl) stay outside the main study.

Run the following command separately, with the same environment as the BF16 collection and a fresh output path.

```sh
taskset -c 0-13 python hints.py --model "$MODEL_DIR" --out "$out/hints.jsonl"
```

## Test the adapter switch separately

To check the [saved digests](probe.json) without the model, use `python -BS probe.py`. To repeat the measurement, use the same environment and CPU settings as above. Wait for the collector to finish first.

```sh
taskset -c 0-13 python probe.py --model "$MODEL_DIR" --out "$out/probe.json"
python -BS probe.py --out "$out/probe.json"
```

[Schism](../../forge/README.md) attaches a rank-one adapter in memory to 120 text projections. It draws a random unit vector with seed 73 and uses strength 0.6. There is no fitting step. The two questions concern a weekday and an ocean. Each pass records a digest of every next-token score for both questions, in row order as contiguous float32 values on the original little-endian CPU. The model runs in BF16. Check that the adapter changes scores on both questions, that disabling it restores every score and that turning it back on recovers the first edited result. The full run checks the tensors directly. The offline check can compare only the saved digests and metadata. Compare within each run since software or hardware differences can change the scores.
