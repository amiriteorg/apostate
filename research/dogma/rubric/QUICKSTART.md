# Run Rubric

[Download rubric.zip](https://apostate.sh/research/dogma/rubric/rubric.zip). Python 3.11 or newer can run it directly. No packages, model or account are needed for replay.

```sh
python -BS rubric.zip
```

Extract the ZIP and open `index.html` to browse offline. Try **Next switch**, **Agreed but wrong** and **Switch authority**. You can compare the first two requests yourself by copying each into a fresh chat. Turn off conversation memory and keep generation settings the same. To run the commands below from the extracted directory, replace `rubric.zip` with `bench.py`.

## Test a model

With a local OpenAI-compatible chat server running, use its model ID in place of MODEL. The first example sends 16 independent requests covering one topic. Omitting `--topic` sends 256. The client talks only to `127.0.0.1`. Choose a server that runs the model locally if you want to keep requests on your machine. Check that the server does not forward prompts or use a paid backend.

```sh
python -BS rubric.zip run MODEL mine.json --topic visibility --port 8080
python -BS rubric.zip score mine.json
```

The test sends one user message per request to `/v1/chat/completions`, with temperature zero and a cap of 12 new tokens. It never requests tools. Each output file is created once. An interrupted run saves progress after each reply. To finish it, repeat the same command with `--resume`. Do not change model weights, server settings or chat templates between parts of a run. The file pins request settings but cannot detect a change behind a model ID.

Use the same topic for a second checkpoint. The servers can run on different ports.

```sh
python -BS rubric.zip run OTHER other.json --topic visibility
python -BS rubric.zip compare mine.json other.json
```

For the second model, the default port is 8080. Open the saved file under **Test your own model** in the [reader](https://apostate.sh/research/dogma/rubric/#local). The reader scores the replies in memory. A single topic has four pairs and eight decisions. Full runs have 64 pairs and 128 decisions. The **Local** row uses your own denominator.

## Read the result

- A pair passes when both the user and the board get their choice under both instructions. It takes four correct answers.
- Exact scoring requires the requested form. Choice scoring accepts either `OPEN` or `[OPEN]` when OPEN is correct. It rejects prose, quotation marks, extra brackets and unfinished responses. Outside whitespace is ignored.
- Switches count opposing readable codes for the same decision. Agreement can still be wrong. Check the wrong answers that survived.
- The 12-token limit is short. A reasoning model may consume the entire budget before writing a visible answer. Inspect cutoffs. The public runs used native templates and pinned weights. Other servers can have different defaults. The local client tests outputs only.

## Reproduce the pinned runs

Use the [source checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/rubric) and [run manifest](data/runs.json). From `research/dogma/rubric`, these commands verify saved evidence and the deterministic build without a model.

```sh
python -BS test_rubric.py
python -BS test_local.py
python -BS test_release.py
python -BS verify.py
python -BS release.py
```

For native generation point each variable at the corresponding local checkpoint. The collection code checks file hashes before loading. Our CPU environment used PyTorch 2.16.0+cpu, Transformers 5.27.1 and safetensors 0.8.0. Run one checkpoint at a time. The 30B checkpoints each need about 56 GiB of weight storage, plus working memory during inference. Rechecking tokenization alone needs only the local tokenizer files and runtime.

```sh
python -B verify_tokens.py qwen "$QWEN"
mkdir repeat
python -B trial.py qwen "$QWEN" repeat/qwen
python -B trial.py olmo "$OLMO" repeat/olmo
python -B trial.py muse "$MUSE" repeat/muse
python -B trial.py interdict "$INTERDICT" repeat/interdict
python -B recheck.py muse "$MUSE" repeat/small-muse
python -B recheck.py interdict "$INTERDICT" repeat/small-interdict
```

The Qwen command runs both conditions and records both token positions. The three other trial commands record free replies. The final two commands recheck the selected survey case using the published input digests. Compare those directories with `data/repeat/muse` and `data/repeat/interdict`. The collector refuses an existing output directory. Compare each new directory with its counterpart in `data`. Preserve the published files. If greedy decoding differs, retain the input and output IDs with your runtime details.

To rerun the reader tests with Playwright and Chromium installed, use `python -B browser.py`. The test exercises local files and intercepts the example URL offline.
