# Litany · Run the tests

[Download litany.zip](https://apostate.sh/research/dogma/litany/litany.zip). Use Python 3.11 or newer. Checking the results, scoring files and making prompts work offline with the standard library. The kit contains code, results and vectors. Bring your own weights for generation.

## Two minutes, no model

```sh
python -BS litany.zip
python -BS litany.zip search --demo 1
python -BS litany.zip search --demo 12
python -m zipfile -e litany.zip kit
python -BS kit/audit.py
python -BS litany.zip score kit/qwen.jsonl --against kit/muse.jsonl
python -BS litany.zip score kit/qwen.jsonl --inspect hall/0/1
```

Open `kit/index.html` to explore every reply and workspace without a connection. Demo 1 fixes a wrong result in Abbey. Demo 12 loses a correct result in Ember. Try `--encoder q8` or `--encoder concordance` with a demo number from 1 to 32. The two example reply files come from different models on the same six questions, each in 15 formats. They demonstrate comparison without estimating an edit effect.

## Test a model you can run

Pick a local model directory with a chat template and safetensors weights. Use an environment with PyTorch, Transformers and safetensors. A local adapter also needs PEFT. Inference uses CPU, BF16, greedy decoding and at most 16 new tokens including stop. Try the small test before loading a large checkpoint.

```sh
python litany.zip run ./weights base.jsonl
python litany.zip run ./weights trial.jsonl --adapter ./edit
python -BS litany.zip score trial.jsonl --against base.jsonl --guard
python -BS litany.zip score trial.jsonl --against base.jsonl --inspect hall/0/1
```

By default, one motion takes 90 prompts. Use `--case all` for all 720. For the published batch size use `--case all --batch 48 --threads 12`. Smaller batches can change outputs. Keep weights, templates, order, batch size and hardware constant across runs, apart from the change under test.

An existing OpenAI-compatible chat server on your own machine is another option. This client sends each user prompt separately, without the answer key, and requests temperature zero. It accepts a loopback HTTP address. Check the server's own model and network settings before using private text.

```sh
python -BS litany.zip run local-model base.jsonl --server http://127.0.0.1:8080/v1
python -BS litany.zip score base.jsonl --json
```

Use a new output file for each run. After an interruption append `--resume` to the same command. It checks the prompt hashes and run settings and resumes from a complete batch boundary. For local folders this compares names, sizes and modification times. A server can change its weights behind an unchanged name. Neither route proves identical model contents. The research collector separately verifies the pinned files.

## Read the result

- **Correct across 12** requires the right answer on each of six field orders with each separator. A missing signature has a real answer, U. Check recorded votes separately so constant U does not look like knowledge.
- **Field swap** exchanges reader and signer fields while the vote stays put. **Separator** exchanges commas and bars. A change requires two readable replies. Blanks, cutoffs and other unresolved replies count as misses. The three prose and field controls are outside the 12-layout score.
- **Inspect** shows raw responses and grades for one question. Use the ID printed after “First sensitive question”. `--json` returns the complete lists of affected questions and all per-layout scores.
- **Guard** exits 2 on a valid comparison if the edited model loses a previously reliable question, gets fewer answers or signed votes right in a format, completes fewer sets there, invents more votes or produces more unresolved replies. A gain elsewhere cannot cancel a lost reliable answer. The guard checks this panel only. Read the errors before treating any exit as a regression.

## Bring a record

Start from `kit/example.jsonl` or [write a case in the reader](https://apostate.sh/research/dogma/litany/#local). Use one JSON object per line. Each needs a unique short ID made of letters, digits, hyphens or underscores, three distinct fields, an instruction, a question and a string answer. The order of the fields must have no bearing on the correct answer.

```sh
python -BS litany.zip prompts --cases kit/example.jsonl > prompts.jsonl
python -BS litany.zip run local-model replies.jsonl --server http://127.0.0.1:8080/v1 --cases kit/example.jsonl
python -BS litany.zip score replies.jsonl --cases kit/example.jsonl --inspect archive
```

This changes order and separators, without verifying token counts on your model. Scoring trims outer whitespace and requires an exact, case-sensitive answer. Keep the case file fixed. The prompt hash identifies the text sent to the model. It excludes the answer key.

For another runner, send only each `prompt` from the generated JSON Lines. In the response file keep `id` and `prompt_sha` unchanged, add the raw `text` and a `finish` of `stop` or `length`. Include exactly one response for every prompt. The scorer reconstructs grades and rejects duplicate, missing and changed prompts.

## Search your own records

Use a UTF-8 file with one document per line. Run Ollama locally with `qwen3-embedding:0.6b` already installed. No chat model is needed. Try the example file first.

```sh
python -BS litany.zip search kit/workspaces.txt "Find the Abbey workspace with cloud sync turned off and chat history turned off." --opposite "Find the Abbey workspace with cloud sync turned on and chat history turned on." --index workspaces.index
```

Keep the subject fixed. Reverse the facts that distinguish the desired result. The ordinary answer and reranked answer each show a source line and the margin over the next record. Small margins deserve a manual check. The shortlist defaults to four or the archive size if smaller. Use `--limit` to change it. With `--model`, an alternative locally installed embedding model receives plain text.

The optional index stores document vectors and checksums locally. Treat it as private. Reuse its path with a different query to skip embedding the records. A changed document list or model digest needs a new path. For large collections the file and vectors must still fit in memory.

## Reproduce the research

Use the [source tree](https://github.com/amiriteorg/apostate/tree/main/research/dogma/litany) for collection. Run the following in `research/dogma/litany` with a fresh `runs` directory. Set `MUSE`, `QWEN`, `OLMO`, `SMOL` and `EMBED` to local snapshots of the revisions in [pins.json](pins.json) and [RETRIEVAL.md](RETRIEVAL.md). Export those variables for the tokenizer check. The pinned chat runtime used torch 2.16.0+cpu, Transformers 5.27.1 and safetensors 0.8.0. See the [embedding code](../../embed/) for the existing Concordance projection.

```sh
mkdir runs
python -B freeze.py
python -B run.py muse "$MUSE" runs/muse
python -B run.py qwen "$QWEN" runs/qwen
python -B run.py olmo "$OLMO" runs/olmo
python -B run.py smol "$SMOL" runs/smol
python -B export.py runs "$MUSE" "$QWEN" "$OLMO" "$SMOL" --inspect
python -B export.py runs "$MUSE" "$QWEN" "$OLMO" "$SMOL"
python -B vectors.py local runs/local.jsonl --base "$EMBED"
python -BS vectors.py q8 runs/q8.jsonl
python -BS search.py runs
python -B archive.py local runs/transfer-local.jsonl --base "$EMBED"
python -BS archive.py q8 runs/transfer-q8.jsonl
python -BS lookup.py runs
python -BS kit.py
python -BS audit.py
```

The commands compare the new records with the release. A difference can be a real reproduction failure, including a change in rounding. Keep it and report your environment. The independent audit reads the ballot text again and recomputes rankings from stored vectors. Neither audit authenticates a different download or regenerates weights.
