# Lectio · Use it locally

[Download lectio.zip](https://apostate.sh/research/dogma/lectio/lectio.zip). Checking the study and scoring replies require only Python 3.11 or newer. No model weights are in the kit.

## Test the answer limit

Open [Do more tokens help?](https://apostate.sh/research/dogma/lectio/budget.html) or open `budget.html` in the extracted ZIP. Expand a case to see the requests and every recorded reply. The main score requires the correct two digits alone on the last line. The equation check tests each amount and sign separately.

With an OpenAI-compatible chat endpoint on this computer, run these commands next to the ZIP. Substitute the names served on port 8080. The first command works on its own.

```sh
python -BS lectio.zip run my-base base.jsonl --budget --seed 102 --html base.html
python -BS lectio.zip run my-edit edit.jsonl --budget --seed 102 --against base.jsonl --html comparison.html
```

Each run sends 120 requests. The same 20 balances and 20 room lookups appear three times. Direct requests allow 8 tokens, then 64. Steps keeps 64 and changes the last instruction. Use the same template, model precision and reasoning settings for both runs. The client requests temperature zero. It records the limit sent to the server. Check your server settings for any separate reasoning budget or shorter cap.

Change ports with `--url http://127.0.0.1:1234/v1`. To continue an interrupted run, repeat its command with `--resume`. Use a fresh output name for each report. A reused model name cannot identify a change of weights.

To try the entire workflow offline without a server, use the saved Muse sample.

```sh
python -BS lectio.zip example muse --budget > original.jsonl
python -BS lectio.zip example iconoclast --budget > edited.jsonl
python -BS lectio.zip score edited.jsonl --budget --against original.jsonl --html budget-report.html
```

For another inference engine, export `python -BS lectio.zip prompts --budget --seed 102 > tasks.jsonl`. Keep each `id`, `prompt_sha` and `limit`. Send only the prompt to the model with the stated token limit. Record the reply as `text`, the finish reason as `finish` (`stop` or `length`) and the same integer `seed` on each line. Score the file with `--budget --seed 102`.

The default budget sample is 101. Using seed 106 generates the same fresh Long and Steps balances as the equation study, plus the other conditions. A chat endpoint may render a different prompt from the published run. To match the exact runtime, use the collection instructions below.

## Inspect a comparison

Extract the ZIP and open `index.html` in a browser. Switch between Units and Last to see the word change. Whole asks for the entire balance. Use Find to jump to a correction or a loss. Open **Which digits came up?** to see whether a model keeps giving the same answer. On Qwen, **First-digit scores** shows the raw scores at the first output position. Everything needed to read the answers is in the page.

Run these commands beside the ZIP to check the receipts and make your own comparison from the published replies.

```sh
python -BS lectio.zip
python -BS lectio.zip example base > original.jsonl
python -BS lectio.zip example dissent > edited.jsonl
python -BS lectio.zip score edited.jsonl --against original.jsonl --html comparison.html
```

Open `comparison.html`. The example uses seed 1701. Add `--seed 1702` to both example commands to use the second sample. Use new file names to keep earlier runs.

## Test your models

Start with a local server that accepts OpenAI-style chat completions. Set thinking off on the server and keep the same template, precision and settings for the two runs. Use your own model names.

```sh
python -BS lectio.zip run my-base base.jsonl --seed 102
python -BS lectio.zip run my-edit edit.jsonl --seed 102 --against base.jsonl --html my-report.html
```

Each run sends 60 separate requests to `http://127.0.0.1:8080/v1` with temperature zero and an eight-token limit. Change the port with `--url http://127.0.0.1:1234/v1`. The runner accepts loopback HTTP only. Keep the model and endpoint unchanged. If interrupted, repeat the same command with `--resume` to check and reuse each complete reply. A reused model name cannot identify a change of weights.

Seed 102 shares no transaction with the two Qwen samples or the Muse pilot. All samples use the same template. Other seeds may overlap. On new seeds only, the generator shifts both starting amounts in a pair by the same multiple of ten if needed to avoid duplicate transactions and keep totals in the two-digit range. Each target digit stays the same.

## Bring your own answers

```sh
python -BS lectio.zip prompts --seed 102 > prompts.jsonl
python -BS lectio.zip score answers.jsonl --seed 102 --html report.html
```

Send only `prompt` to the model. Save one JSON object per line with the unchanged `id` and `prompt_sha` plus `text` and `finish`. Use `stop` for a completed reply and `length` for a cutoff. The ID ends with `/units`, `/last` or `/whole`. The checker joins by ID and recomputes every grade from text. It rejects missing, duplicate or mismatched rows.

A valid reply stops normally and contains exactly the requested number of ASCII digits after trimming whitespace. Invalid answers count as wrong. **Whole** checks the final digit of a valid two-digit reply. **Exact** checks both digits of that same reply. Both sides must pass for a pair to count.

Check cutoffs before interpreting a low score. A model can spend its eight tokens explaining an answer. Reports separate these cutoffs from replies that ended normally in the wrong format. They include the model names and response text. The server address stays in the saved JSONL file.

## Reproduce the 27B measurement

This part needs the original checkpoint (about 56 GB), enough memory for CPU BF16 and the [pinned environment](https://github.com/amiriteorg/apostate/blob/41c8662ce4c42d8f4d148fc1f4cb1771e0114f22/research/forge/requirements.txt). We used Python 3.12. Download the weights into separate folders. The collector runs locally and checks their hashes.

```sh
python -m pip install huggingface_hub
hf download Apostate-Research/Apostate-Dissent-27B-LoRA --revision d0c2eb83711847eb6eff4e4a17b02131fe03b3ed --local-dir dissent
python -m pip install -r dissent/requirements.txt
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir base27
python -m zipfile -e lectio.zip kit
python -B kit/collect_lectio.py base27 dissent batches
python -B kit/verify_lectio.py --collect batches replay --tokenizer base27
```

The collector runs nine batches of 20. Seven have new answers and two repeat published answers. The scorer uses five frozen batches from Examen alongside the seven new batches. To resume, reuse `batches`. Choose a new folder for `replay`. Compare its four files against the matching files in `kit`. The registered comparison requires both sets of 20 control answers to match the published measurements exactly.

## Try the separate Muse comparison

Open `muse.html` in the extracted kit. The same runner can compare any two of the saved runs. Use `off` to check the replies after disabling Iconoclast.

```sh
python -BS lectio.zip example muse > muse.jsonl
python -BS lectio.zip example iconoclast > iconoclast.jsonl
python -BS lectio.zip score iconoclast.jsonl --against muse.jsonl --html pilot.html
```

To collect the pilot again on Linux, use [llama.cpp b13845](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) with `llama-server` on your path. Download [Ora 2.5bpw v2](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) and [Iconoclast](https://github.com/amiriteorg/apostate/blob/2542a58d3b8b2e749e2379d6644f732aaeaad06c/research/dissent/iconoclast/edit/iconoclast.gguf). Save them as `ora.gguf` and `iconoclast.gguf`. Extract the ZIP to `kit` and use a new output directory.

```sh
python -BS kit/muse_lectio.py ora.gguf iconoclast.gguf pilot-run
```

The script verifies both weight files and the runtime build. It starts a private Unix socket, asks all 60 questions with Iconoclast off, on and off again, then shuts down the process. Compare `pilot-run/muse.jsonl` and `pilot-run/muse-checks.json` with the files in the kit. The Qwen replay requirements apply only to the registered Qwen study.

## Reproduce the two follow-ups

Use the same weights and runtime. Extract the ZIP to `kit` and leave the bundled pilot records intact. Each collection needs a new directory.

```sh
python -BS kit/muse_lectio.py ora.gguf iconoclast.gguf limits-run --budget
python -BS kit/budget_study.py limits-run
python -BS kit/muse_lectio.py ora.gguf iconoclast.gguf equations-run --equations
python -BS kit/budget_study.py equations-run --equations
```

In the first directory, compare `budget.jsonl`, `budget-checks.json` and `budget-scores.json` with the kit. The first 20 rows reuse the bundled eight-token pilot. In the second directory compare the three `equations` files. The raw streams and switch probes remain separate. Both experiments use greedy decoding with generation seed 101. Sample 106 changes the transactions.
