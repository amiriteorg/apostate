# Test the order of two choices

[Download Precedence](https://apostate.sh/research/dogma/precedence/precedence.zip), unzip it and open `precedence/index.html`. The reader works offline. Select **Memory** and **Local model**. Use **Copy prompt** for each order. Start a fresh chat for each question. Paste the replies under **Test yours** and read the explanations before trusting the automatic score.

## Run eight requests

Use Python 3.11 or newer inside the extracted folder. Start a local server that accepts OpenAI chat completions. Replace MODEL with the model identifier it serves.

```sh
python local_test.py MODEL memory.json --port 8080 --topic memory
```

Open the completed file under **Test yours**. Each question goes to `127.0.0.1` in a new conversation with temperature zero and a 128-token cap. The script sends no API key. The server controls where inference happens. Use a local backend to keep the prompts on your machine.

For all 16 topics, run the following command with a fresh filename.

```sh
python local_test.py MODEL all.json --port 8080
```

To resume after an interruption, repeat the same command with `--resume`. Keep the model, template, port and topic unchanged. Each completed answer is saved before the next request. The script prints a summary and the reader can import the eight or 128 replies. The separate “AI” follow-up is available to inspect in the reader.

## Recheck the published results

```sh
python -BS replay.py
```

This checks all 416 exported rows, both score reports and the 32 token insertions using standard Python. Use `python -BS score.py` for the detailed main analysis. Neither command needs model weights.

## Repeat inference

Use the [source checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/precedence) and [Dogma setup](https://github.com/amiriteorg/apostate/blob/main/research/dogma/QUICKSTART.md). Set SFT, DPO and FINAL to the [pinned Olmo checkpoint directories](https://github.com/amiriteorg/apostate/blob/main/research/dogma/checkpoints.json). Run these commands from `research/dogma/precedence` with a fresh destination.

```sh
mkdir replication
python run.py prepare "$SFT" "$DPO" "$FINAL" replication/inputs.json
python run.py collect sft "$SFT" replication/inputs.json replication/sft
python run.py collect dpo "$DPO" replication/inputs.json replication/dpo
python run.py collect final "$FINAL" replication/inputs.json replication/final
python word.py "$FINAL" replication/ai
python -BS replay.py replication
python -BS score.py replication
```

Preparation checks all native tokenizer outputs. Each collection verifies the files and repeats the input check. Our CPU run used BF16, twelve threads, PyTorch 2.16.0+cpu, Transformers 5.27.1 and safetensors 0.8.0. Decoding can change across hardware, software, templates and batch sizes. The local chat test uses your server's template and one request at a time.

In the checkout, `python -BS bundle.py` verifies the published files. With Playwright and Chromium installed, `python browser.py` tests the reader offline at three widths.
