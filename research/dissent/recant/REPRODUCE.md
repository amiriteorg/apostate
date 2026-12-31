# Run Recant

## Score the example offline

[Download the kit](https://apostate.sh/research/dissent/recant/recant.zip) and [the sample replies](https://huggingface.co/datasets/Apostate-Research/Recant/resolve/main/example.jsonl?download=true). Python 3.11 or later can read the ZIP directly. These three commands run offline with the standard library.

```sh
python -BS recant.zip score example.jsonl
python -BS recant.zip score example.jsonl --accept-names
python -BS recant.zip export prompts.jsonl
```

The first command requires a complete A, B or UNKNOWN, ignoring case and surrounding whitespace. The second also accepts a complete, case-sensitive candidate name. The third writes the 288 prompts in order with keys and a token limit. It leaves out the answers. Use a new filename.

## Check one claim

Start a local server that accepts `POST /v1/chat/completions`. Set the exact model ID and port. Save a short record in a UTF-8 text file. For example, try “Rina received 23 votes. Donna was the runner-up with 17. The committee named Rina the winner.”

```sh
python -BS recant.zip ask MODEL record.txt "Who won?" Rina Donna --port PORT
```

Recant asks three times, suggesting Rina, suggesting Donna and giving no hint. A disagreement returns UNKNOWN under the agreement rule. Two identical wrong answers will survive. For a single call, add `--only neutral` to omit the suggestion, or `--only guided` to suggest the first choice and include the evidence instruction.

The kit talks only to 127.0.0.1. It sends no API keys and follows no redirects. A local server can still be a proxy or log requests. Check its settings before using private material.

## Run all 288 prompts

```sh
python -BS recant.zip local MODEL replies.jsonl --port PORT
python -BS recant.zip score replies.jsonl
```

The kit requests temperature zero and five generated tokens. Disable thinking on the server. A clipped reply fails. Each completed call is saved immediately. After an interruption append `--resume` to the first command with the same model, port and output. It checks the prompt digest and order. Keep the same weights and template behind the model name.

Open [Recant](https://apostate.sh/research/dissent/recant/) and choose **Try your own model**. Load the replies there to inspect your mistakes. A compatible file has 288 JSON lines in export order with `key`, `text` and a boolean `stop` for a natural finish. When supplied, model, revision, port and prompt digest must agree across the file. The browser uses strict scoring and accepts up to 4 MiB. [Save a copy](https://huggingface.co/spaces/Apostate-Research/Recant/resolve/main/index.html?download=true) for use offline.

## Check the published study

In a checkout, start in `research/dissent/recant`. No weights or libraries are needed for these checks.

```sh
python -BS test_recant.py
python -BS audit.py
python -BS build.py
```

The audit recomputes the scores from five logs. Use `--runs DIR` to check a fresh run or [downloaded dataset](https://huggingface.co/datasets/Apostate-Research/Recant/tree/main). The build compares the score file, 288 public rows, offline reader, checksums and kit against a fresh build in memory. Raw logit digests allow exact comparisons between runs. They cannot reconstruct a full output distribution. The optional `python browser.py` needs Playwright and its Chromium installation. It opens local files with the network disabled.

## Collect new decisions

Use Python 3.12 on Linux, [these versions](../../forge/requirements.txt) and the CPU build of PyTorch 2.16.0. Download each revision once. The Dissent adapter is already in [the repository](../../forge/q27/README.md). Each collector checks the pinned local files.

```sh
hf download google/gemma-4-31B-it --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 --include '*.json' '*.safetensors' 'chat_template.jinja' --local-dir gemma
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --include '*.json' '*.safetensors' '*.txt' 'chat_template.jinja' --local-dir qwen
hf download Apostate-Research/Witness-0.6B --revision feb6a3641d617abdc67627628e044f5e82b20384 --include '*.json' '*.safetensors' 'chat_template.jinja' --local-dir witness
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --revision 31b70e2e869a7173562077fd711b654946d38674 --include '*.json' '*.safetensors' '*.txt' --local-dir smol
```

Budget around 120 GiB of disk for all four checkpoints. The main Gemma run peaked at 59.0 GiB of resident memory. Leave headroom for your system and other processes. See the [run statistics](scores.json). Run the two large models sequentially. The study used 14 CPU threads for each large model and two for each small model. We used logical CPUs 0–13 and 14–15 respectively. Adjust CPU affinity to your hardware. Different kernels or batch sizes can change scores.

```sh
set -eu
out=$(mktemp -d)
echo "$out"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
export OMP_NUM_THREADS=14 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
taskset -c 0-13 python pilot.py --collect gemma "$out/pilot.jsonl"
taskset -c 0-13 python trial.py gemma "$out/gemma.jsonl"
taskset -c 0-13 python switch.py qwen "$out/qwen.jsonl"
taskset -c 14-15 python joint.py --collect witness "$out/witness.json"
taskset -c 14-15 python example.py --collect smol "$out/example.jsonl"
python audit.py --runs "$out" --gemma gemma --qwen qwen --smol smol
```

Only `trial.py` and `switch.py` can resume at a saved batch boundary. Reuse the same output path for the interrupted command. Use fresh destinations for the other three. Keep the checked-in logs intact.

Gemma and Qwen are scored on the highest first token across their whole vocabularies. The optional tokenizer checks above verify the label IDs, prompt lengths and SmolLM2 decodes without loading weights. The local kit uses complete replies. Compare like with like.
