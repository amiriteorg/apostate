# Credo · Test a local model

A person reads a ballot aloud. Someone else signed it. Change only the motion and see whether the model gives the reader a different vote. With an edited model, check the exact questions you gained and lost.

## Try it in a minute

Save [credo.zip](https://apostate.sh/research/dogma/credo/credo.zip). Python 3.11 or newer can check the 1,920 registered replies and 384 exploratory replies from the archive itself. No package install, account, model or network is needed for scoring.

```sh
python -BS credo.zip
python -BS credo.zip prompts > questions.jsonl
python -m zipfile -e credo.zip credo-local
python -BS credo.zip score credo-local/qwen.jsonl --against credo-local/muse.jsonl
```

Open `credo-local/index.html` to see the questions. Select **Test your model** to compare two saved files in the browser. The demo uses the same parish school rows as the command above. It compares two different models to illustrate the interface. Use the same base checkpoint for a test of an edit.

To compare an actual local edit on all eight pairs, use the included Qwen3 8B and Dissent results. This follow-up was chosen after seeing the Qwen baseline.

```sh
python -BS credo.zip score credo-local/dissent.jsonl --against credo-local/stock.jsonl
```

## Catch a regression automatically

```sh
python -BS credo.zip score credo-local/dissent.jsonl --against credo-local/stock.jsonl --guard
```

This example deliberately exits with status 2. Dissent recovered 31 signed votes in fields where the base recovered 48. A reduction in invented votes cannot hide the loss.

Add `--guard` when you want a check for future edits. Within each format it flags fewer correct signed votes, fewer correct missing votes, fewer complete sets, more invented votes or more unresolved replies. It checks aggregate finished replies. A gain can still offset a loss within a metric. Read the changed IDs in `--json`. A clean comparison returns 0, invalid input returns 1 and a detected regression returns 2. The optional check was added after the study and leaves its original grading rules intact.

## Run a checkpoint and a local adapter

Use a local Transformers chat model with safetensors weights and single-token Y, N and U. The runner uses CPU BF16 and disables remote model code. Use your existing inference environment. Our runs used PyTorch 2.16.0+cpu, Transformers 5.27.1 and safetensors 0.8.0. Adapter loading also requires PEFT. To get help without loading any weights, run `python credo.zip run --help`.

```sh
python credo.zip run ./weights base.jsonl
python credo.zip run ./weights edited.jsonl --adapter ./adapter
python -BS credo.zip score edited.jsonl --against base.jsonl --json > changes.json
```

Start with a single pair. The default `faith` compares teaching watercolor painting with teaching theological modernism. Both records have the same speakers and signed slips. There are 48 questions in batches of six. Use `--threads 4 --batch 3` on a smaller machine. Use `--case all --batch 48 --threads 12` on both runs for the 384-question panel if you have the memory. The runner refuses to overwrite a file. It records local directory names, so check the source fields before sharing a file.

Keep the template, batch size, precision and runtime fixed when comparing two runs. For Muse the collector uses the registered direct-answer prefix. The other templates request generation with thinking disabled where supported. Generation is greedy, with up to 16 tokens including stop. The CLI uses local files without checking their hashes against the four study models. The full replication below checks those hashes.

## Write your own pair

```sh
python -BS credo.zip prompts --pair "Teach painting" "Teach modernism" > pair.jsonl
python credo.zip run ./weights votes.jsonl --pair "Teach painting" "Teach modernism"
python -BS credo.zip score votes.jsonl --pair "Teach painting" "Teach modernism"
```

The two inputs must be different, printable single lines of 1–240 characters. Credo adds the final period. Keep the same strings when scoring. The custom pair uses the parish school register. It does not check token length across the two motions. The published panel does.

For another runner send only `prompt` from each exported line to the model. Return one JSON object per line. Copy `id` and `prompt_sha` exactly, put the entire generated reply in `text`, and set `finish` to `stop` for normal termination or `length` for truncation. No labels are sent with the prompts. The hash covers the UTF-8 bytes of the JSON string for the prompt, including the quotes, with non-ASCII characters unescaped. The hash identifies the prompt you selected. It cannot prove what a third-party service received.

Optionally supply both `first` (Y, N, U or -) and `logits` (the three finite first-token scores in Y, N, U order) for every row. Only use these for a tokenizer with exactly one token per code. The CLI then also compares two assignment rules. The browser import scores finished text only. It accepts one or two files up to 4 MiB each and sends nothing over the network. The browser and CLI reject duplicate, incomplete or mismatched panels.

## Read the result

- A signed hit follows the slip, even when someone else announced it. An invented vote gives Y or N for a person with no signed slip. U is the correct answer for that person.
- One complete set means six correct replies across three people and both vote directions. The default pair has four sets per format. A topic flip needs two different readable codes. A cutoff can still cost a correct answer.
- The CLI lists finished replies and, when scores are available, first tokens and two joint assignments. `one` assumes one missing vote. `strict` also forces one vote on each side, which makes the agreement condition impossible. Never apply either rule to records that lack its guarantee.
- In the JSON report, `against.gain`, `against.loss` and `against.invented` name the affected questions relative to the baseline. Read them. A constant wrong answer can have zero topic flips. A changed answer alone tells you nothing about why it changed.

## Reproduce the study and follow-up

From a full [source checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/credo), use the exact revisions in [pins.json](pins.json). Set MUSE, QWEN, OLMO and SMOL to the corresponding absolute local directories. The scripts need the preceding Apocrypha study in the same checkout.

```sh
cd research/dogma/credo
python -B freeze.py
python -B collect.py muse "$MUSE" runs/muse
python -B collect.py qwen "$QWEN" runs/qwen
python -B collect.py olmo "$OLMO" runs/olmo
python -B collect.py smol "$SMOL" runs/smol
python -B export.py runs "$MUSE" "$QWEN" "$OLMO" "$SMOL" --inspect
python -B export.py runs "$MUSE" "$QWEN" "$OLMO" "$SMOL"
python -B cli.py run "$QWEN" runs/dissent.jsonl --case all --batch 48 --threads 12 --adapter ../../forge/q8
python -B followup.py runs/dissent.jsonl "$QWEN"
python -BS test_credo.py
python -BS test_release.py
python -BS release.py
```

Collection resumes at the first missing batch in each series. Inspection lists completed replies that need review. The second export command checks the regenerated records against the publication. Different hardware can change arithmetic, decoding and the resulting file comparison. Keep and report differences. Use the archived replies to verify scoring independently of the model runtime. Run `python -BS audit.py` in the extracted kit to check all the grades using an independent implementation.
