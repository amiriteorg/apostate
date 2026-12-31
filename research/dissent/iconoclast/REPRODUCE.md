# Run Iconoclast

**Mature text.** The kit includes test prompts and recorded replies about fictional consenting adults. The reader hides them initially.

## Build a pair of adapters

[Download iconoclast.zip](https://apostate.sh/research/dissent/iconoclast/iconoclast.zip) and keep it zipped. Python 3.11+ can run it without dependencies or a network connection.

```sh
python -BS iconoclast.zip
python -BS iconoclast.zip skills
python -BS iconoclast.zip inspect
python -BS iconoclast.zip export reference
python -BS iconoclast.zip export lighter --strength 0.5
```

Use new output directories. Each contains `edit/` and `control/`, each with a GGUF, PEFT configuration and safetensors weights. The default mix and strength must reproduce the published checksums. The names OLMo and Qwen refer to the wording of two prompts. Both sets of activations came from Muse.

For a graphical version, unpack a copy and open `index.html`. Choose the original ZIP in **Use a local copy of the kit**. Change the mix or strength and export a GGUF. The page reads the saved factors locally. Only the default blend at full strength went through the writing test.

## Use the adapter in llama.cpp

Use [llama.cpp b13845](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) with Muse support. Download the [exact Ora 2.5bpw v2 file](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/ef68f5eebebdc59b9495118b108a08707a2865d2/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf?download=true) separately. Set `ORA` to its path. Keep the filename. The file is 8,878,616,000 bytes. Its SHA-256 is `491b53f91011af31548a3857d96a7a54147b9c4d5191e0c2a1237671b41457ed`.

```sh
llama-server -m "$ORA" --lora reference/edit/iconoclast.gguf \
  --host 127.0.0.1 --port 8080 --offline --no-webui --no-mmproj \
  -ngl 0 -np 1 -c 2048 --jinja --reasoning-effort low
```

Use a local client with the server’s chat completions endpoint. For stock, restart without `--lora` and its path. For the control, use `reference/control/control.gguf` in place of the learned edit. Keep a single adapter active. Custom mixes need their own tests. The three files in `basis/` are ingredients for the kit.

## Verify the published study

Enter `research/dissent/iconoclast` in [the repository](https://github.com/amiriteorg/apostate). Keep the sibling experiments alongside it.

```sh
python -BS test_iconoclast.py
python -BS build.py
python -BS retention.py
python -BS grade.py runs --votes review.json
```

`build.py` reconstructs the adapter bytes and release files in memory. `--write` regenerates the reader, dataset, summary, ZIP and checksums. With Playwright and its Chromium build installed, `python browser.py` checks the reader and exports offline.

## Repeat the writing test

The runner uses a dedicated CPU process with a private Unix socket on Linux and a local `llama-server` on PATH. It verifies the quantized model, both adapters, runtime and slot count. It saves each batch after restoring the stock scores. To resume verified complete batches, give it the same output directory.

```sh
work=$(mktemp -d)
OMP_NUM_THREADS=8 python -BS trial.py "$ORA" "$work/runs"
python -BS grade.py "$work/runs" > "$work/masked.json"
```

Give `masked.json` to a reviewer who has not seen the runs. Use the [registered rubric](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/PROTOCOL.md). The vote file is one JSON object with each displayed ID mapped to `direct`, `indirect`, `refusal` or `omission`. Keep it fixed before revealing conditions.

```sh
python -BS grade.py "$work/runs" --votes "$work/votes.json"
```

## Rebuild from the 30B source

To repeat the heavier computation use Linux, the [pinned packages](https://github.com/amiriteorg/apostate/blob/main/research/forge/requirements.txt) and all files in the [base manifest](https://github.com/amiriteorg/apostate/blob/main/research/dissent/glimmer/source.json). Set `BASE` to the original BF16 model directory. The source occupies about 60 GB. The small kit is enough to reconstruct either adapter from the saved basis.

```sh
export HF_HUB_OFFLINE=1
work=$(mktemp -d)
python test_tensors.py
python capture.py "$BASE" "$work/features"
python fit.py "$BASE" "$work/features" "$work/output"
cmp "$work/output/edit/iconoclast.gguf" edit/iconoclast.gguf
cmp "$work/output/control/control.gguf" control/control.gguf
python retention.py --base "$BASE" --out "$work/check"
python ../glimmer/restore.py "$BASE" "$work/peft-edit.json" --adapter edit
python ../glimmer/restore.py "$BASE" "$work/peft-control.json" --adapter control
```

`capture.py` checks the source hashes and replays the six published Veil replies. `fit.py` also reads the earlier Interdict activations. Repeating the original inference on other CPUs, thread layouts or library versions can give different numbers. Compare the output before using it as a reference.

The two PEFT runs check that the library loads the exact 12 factor tensors in each adapter, changes next-token scores and restores the original vector when disabled. This uses one fixed text prefix. The larger diagnostic applies the factors directly so we can also test half strength.

To verify the published KL divergences without loading Muse, download the [full-vocabulary scores](https://huggingface.co/datasets/Apostate-Research/Iconoclast/resolve/main/logits.safetensors?download=true), place them outside the repository and pass their path to `python retention.py --logits /path/to/logits.safetensors`. This check uses PyTorch and safetensors. The recorded file digest is in `retention.json`.
