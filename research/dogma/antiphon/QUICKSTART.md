# Antiphon · Check a model edit locally

[Download antiphon.zip](https://apostate.sh/research/dogma/antiphon/antiphon.zip). Python 3.11 or newer can check the study and compare saved replies without installing anything. The ZIP contains prompts, code and outcomes. It contains no weights or API keys.

## Start with the 45 lost answers

The kit includes every prompt that Qwen got right and Dissent missed. There are 41 from the twelve layouts and four from the three control formats. To try them on another model, put its local directory in place of `./weights`.

```sh
python -m zipfile -e antiphon.zip kit
python antiphon.zip retry kit ./weights rerun.jsonl
```

Local generation requires PyTorch, Transformers and safetensors. The command reports exactly which answers recovered. These cases were selected because the edit failed them. Run the full panel to compare models.

## See what the edit lost

```sh
python -BS antiphon.zip
python -m zipfile -e antiphon.zip kit
python -BS kit/audit_edit.py
python -BS antiphon.zip compare kit/base.jsonl kit/edit.jsonl --save audit
```

Open `audit/index.html`. Use the loss filter, look at the two raw replies and check how the same question fares when the fields move. The report embeds the prompts and replies. Keep it private for private data. No model or internet connection is needed to read it.

The new directory also contains `prompts.jsonl` with only the previously correct prompts that now fail. Send just the `prompt` text to your model. The answer key stays in `key.jsonl`. A prompt that fails in three layouts has three entries. No directory is overwritten.

## Compare your model and adapter

The runner uses [Litany](../litany/QUICKSTART.md). Start with one motion, six questions and 15 formats. For the full 720 prompts add `--case all` to both runs. For your own three-field cases add `--cases kit/example.jsonl` to both runs and the comparison. Replace that file with your own fixed key. Exact custom answers are case-sensitive after trimming surrounding whitespace.

Local weights need PyTorch, Transformers and safetensors. A local LoRA adapter also needs PEFT. Use local model directories with chat templates. Generation runs on CPU with BF16 weights and a 16-token limit.

```sh
python antiphon.zip run ./weights base.jsonl
python antiphon.zip run ./weights trial.jsonl --adapter ./edit
python -BS antiphon.zip compare base.jsonl trial.jsonl --save changes
python -BS antiphon.zip compare base.jsonl trial.jsonl --guard
```

To use an existing local OpenAI-compatible chat server, specify the model loaded by the server.

```sh
python -BS antiphon.zip run local-base base.jsonl --server http://127.0.0.1:8080/v1
python -BS antiphon.zip run local-edit trial.jsonl --server http://127.0.0.1:8080/v1
```

The client only accepts a loopback HTTP address. Check the server’s own logging, model and network settings. Use a fresh output filename. If a job stops between batches, repeat the same command with `--resume`. Changes behind a server alias are invisible to the client.

For another runner, use `python -BS antiphon.zip prompts`. Keep `id` and `prompt_sha` on each response and supply raw `text` and `finish` (`stop` or `length`). Never include expected answers in model input. The comparison rejects missing, duplicate and mismatched prompts. Your files identify the prompts. You must still keep the templates, model versions and generation settings comparable. The published study also checks token IDs, padded widths and batch positions.

## Retest only the losses

```sh
python antiphon.zip retry changes ./new-weights rerun.jsonl
python -BS antiphon.zip check changes rerun.jsonl
```

The retry command generates and grades replies. Use `--adapter ./revision` with local weights, or a server model name plus `--server http://127.0.0.1:8080/v1`. The check command also accepts independently generated replies to exactly those lost prompts. A retry sends one prompt at a time, which can change answers. It checks familiar errors. Confirm any repair on the full panel under the original conditions and test fresh cases separately.

`compare --guard` exits 2 on **any** correct-to-incorrect change, including the three controls. A different gain cannot cancel it. This is stricter than Litany’s aggregate and across-layout guard. Get both verdicts from `compare --json` by checking `losses` and `litany_guard`. Retry and check return 2 if any selected answer is still wrong. Read the message to distinguish a failed check from an invalid command. If the run had no losses, there is nothing to retry.

## Reproduce the study

Use the [repository](https://github.com/amiriteorg/apostate/tree/main/research/dogma/antiphon) root and the Qwen snapshot in [Litany’s pins](../litany/pins.json). Set `QWEN` to your local folder. Collection used PyTorch 2.16.0+cpu, Transformers 5.27.1, safetensors 0.8.0 and PEFT 0.22.0.

```sh
cd research/dogma/antiphon
python -B run_edit.py "$QWEN" ../../forge/q8 runs
python -B check_edit.py runs "$QWEN" --inspect
python -B check_edit.py runs "$QWEN"
python -BS release_edit.py
python -BS audit_edit.py
```

The collector checks the base and adapter hashes, skips complete validated batches and rejects damaged ones. The exporter checks the saved replies against the tokenizer and release files. Keep any difference and record your environment. The independent audit reads the signatures and recomputes changes and prediction outcomes directly.
