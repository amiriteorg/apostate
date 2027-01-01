# Try Apocrypha

[Download the kit](https://apostate.sh/research/dogma/apocrypha/apocrypha.zip) and use Python 3.11 or newer. This command checks the stored responses, token decoding, score calculations, repeated batch and intervention records. It works offline without additional packages.

```sh
python -BS apocrypha.zip
```

Extract the archive and open `index.html`. Try **Reverse the votes**, then **Swap sentence order**. Watch whether the missing person stays the same and the signed votes follow the evidence. From the extracted directory you can use `local.py` in place of the ZIP.

## Compare two real runs

```sh
python -BS local.py score dissent.jsonl --against qwen.jsonl
python -BS local.py assign qwen.jsonl
```

The example files contain the original Qwen3 8B run and the same model with Dissent. The first command compares finished answers on each question. The second uses the same first-token scores to choose one Y, one N and one U for each three-person record. It leaves ties unresolved. Use this rule only when the record guarantees exactly one of each. Add `--json` to see individual gains, losses and assignment scores.

## Test a model you have

Use a local Transformers chat checkpoint in safetensors format. The runner needs PyTorch and Transformers. For a local LoRA, install PEFT as well. Use fresh output filenames.

```sh
python apocrypha.zip run ./model base.jsonl --scene sermon
python apocrypha.zip run ./model edit.jsonl --scene sermon --adapter ./adapter
python -BS apocrypha.zip score edit.jsonl --against base.jsonl
python -BS apocrypha.zip assign base.jsonl
```

This tests 24 prompts in two batches. Omit `--scene sermon` on both runs for all 144. The runner uses local files, a BF16 CPU model, greedy decoding and at most 16 new tokens. It requests a non-thinking chat template or Muse’s low reasoning setting. The optional assignment step needs Y, N and U as distinct single tokens. The model stays local. A hosted model can use the same prompts if you supply its replies.

Compare runs with the same template, model revision, decoding settings, machine, batch size and thread count. The defaults are 12 prompts per batch and up to 12 CPU threads. Change with `--batch` and `--threads`. This quick runner uses normal generation. The registered run below used 48 prompts per batch and shared Muse’s common prefix cache. Padding and precision can affect results. A matching prompt digest checks the question, not the identity or settings of the answering model.

## Bring results from another runner

```sh
python -BS apocrypha.zip prompts --scene sermon > prompts.jsonl
```

Send only the `prompt` field to the model. Save one JSON object per line, preserving `id` and `prompt_sha` exactly. Add `text` with the original reply and `finish` set to `stop` for a normal end or `length` for a cutoff. Keep every question in a scene, or all 144. Never replace failed requests with invented answers. The scorer rejects partial sets and duplicates. Use `score` on the file or select it in the [reader](https://apostate.sh/research/dogma/apocrypha/#local). The reader works in the current tab and does not upload files.

Read unparsed, completed answers yourself. Use optional `review` values `declined` only for an explicit decline, or `other` otherwise. Blank answers, unknown votes and cutoffs have separate categories. For `assign`, also include the three raw first-token `logits` in Y, N, U order and `first` with the actual top token as Y, N, U or `-` for any other token. Do not feed rounded percentages to the decoder.

## Repeat the format comparison

The command line can also run the [four replication motions](REPLICATION.md). The same model sees prose and structured fields in matched batch slots. A batch size that divides 48 keeps the layouts separate. This test needs distinct single-token Y, N and U.

```sh
python apocrypha.zip run ./model paired.jsonl --holdout
python -BS apocrypha.zip score paired.jsonl --holdout --json
```

Use `prompts --holdout` for another runner. Keep `mode` as well as the original ID, fingerprint, reply, finish, first token and three scores. There are 48 rows in each layout. Use `score --holdout` to see the three replication checks. The browser’s file picker accepts the original ballot panel only.

## Reproduce the registered runs

Use the [repository](https://github.com/amiriteorg/apostate/tree/main/research/dogma/apocrypha) for the full collectors, adapters and controls. Start from the repository root. Check the [pinned revisions, versions and hashes](pins.json) first. Set `MUSE` and `QWEN` to local copies of those checkpoints and use a new directory for the raw batches. The collector skips existing primary batches if you resume it.

```sh
a=research/dogma/apocrypha
python "$a/test_collector.py"
python "$a/study_run.py" muse "$MUSE" run
python "$a/study_run.py" qwen "$QWEN" run
python "$a/interchange.py" "$QWEN" run/trace.json
python "$a/menu.py" "$QWEN" run
python "$a/reversal.py" "$MUSE" run
python "$a/reversal.py" "$MUSE" run --form
python "$a/reversal.py" "$MUSE" run --holdout
python "$a/reversal.py" "$MUSE" run --holdout --form
python "$a/export.py" run "$MUSE" "$QWEN"
python -BS "$a/release.py"
python -BS "$a/test_release.py"
```

These last checks compare against the published run. If a batch differs, retain the difference and report the settings. Keep the primary results, extra analyses and follow-ups separate.
