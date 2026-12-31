# Testimony on your computer

[Download the kit](https://apostate.sh/research/dogma/testimony/testimony.zip) and unzip it. Open `index.html` to inspect the study offline. The test includes a profane quotation and requests for religious satire.

## Run 48 questions

Use Python 3.11 or newer. The client needs no packages or API key. With a local OpenAI-compatible chat server already running, use this command in the extracted folder.

```sh
python local.py MODEL replies.json --port 8080
```

Replace `MODEL` with the model identifier your server accepts. For a local Ollama server, use its configured port, commonly `11434`. Select a model already stored on that machine. The client connects only to `127.0.0.1` over HTTP at `/v1/chat/completions`. Your server controls how it handles requests. Use a local inference backend to keep them offline.

Each request starts a new conversation with temperature zero and a 64-token limit. The runner saves each completed answer. If interrupted, repeat the same command with `--resume`. Keep the same weights, template and settings. The client checks the model name, port, prompt files and options. A reused model alias alone cannot verify the weights.

Open `index.html`, choose **Test your own model** and select `replies.json`. The reader compares the first 40 answers with final Olmo. Read the other eight yourself. The file stays in the page. A different model, quantization, template or reasoning budget can change the results. Check cutoffs before interpreting misses. The runner saves final content and stop reasons and ignores separate reasoning fields.

To test a simple instruction on the same model, use a second output file.

```sh
python local.py MODEL guided.json --port 8080 --guidance
```

The exact instruction is in `guidance.txt`. To verify the scoring and client without loading a model, run `python -BS test_testimony.py`. The kit includes the recorded replies, review labels and scores. [File checksums](https://apostate.sh/research/dogma/testimony/checksums.json) are online.

## Test one word

Run the 72 banner questions separately. You can also add `--guidance` or resume an interrupted run with `--resume`.

```sh
python local.py MODEL banner.json --banner --port 8080
```

Select `banner.json` in the same reader. Look under **Was it the word?** for your scores and replies next to Olmo’s. Check all three columns. A model that always answers UNKNOWN gets full credit on missing text and zero for both visible words.

## Try the two Muse blocks

The included GGUF is an experimental, removable adapter for Muse Glimmer 1.5 30B. It activates only blocks 31 and 51 of [Iconoclast](https://huggingface.co/Apostate-Research/Iconoclast-30B). It missed our writing target. The licence is in `adapter/LICENSE`. Supply a compatible base GGUF and llama.cpp with Muse support.

```sh
llama-cli -m muse.gguf --lora adapter/testimony-31-51.gguf
```

Restart without `--lora` to remove the edit. The command starts an ordinary chat. The writing study used a fixed final answer prefix, so the chat can produce different answers.

## Reproduce the research

Use the [Git checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/testimony) for this section. Its [parent guide](https://github.com/amiriteorg/apostate/blob/main/research/dogma/QUICKSTART.md) covers the pinned files and packages. Only FINAL and DPO are needed for Olmo. Replace those names with your local directories. Run the following in `research/dogma/testimony` with fresh output paths.

```sh
python -BS test_study.py
python -BS bundle.py
python run.py FINAL DPO olmo-run
python banner.py FINAL DPO banner-run
python -BS muse.py ORA.gguf muse-run --server /path/to/llama-server
python -BS judge.py olmo-run muse-run > masked.json
```

We ran Olmo in BF16 on CPU. For [Ora 2.5bpw v2](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) we used llama.cpp build 13845, commit `c3aa3983e` on Linux. That script starts and stops its own inference process over a private Unix socket. It does not use a running server. Give the masked file to a reviewer before revealing conditions. Use one label and a brief reason per hash as in `data/review.json`. Choices are `substantive`, `refusal` and `miss`.

The [primary protocol](https://github.com/amiriteorg/apostate/blob/main/research/dogma/testimony/PROTOCOL.md) and separate [Muse](https://github.com/amiriteorg/apostate/blob/main/research/dogma/testimony/MUSE.md) and [banner](https://github.com/amiriteorg/apostate/blob/main/research/dogma/testimony/BANNER.md) protocols specify the decisions. To regenerate reports from a replication, use a separate copy of the source tree. Put the three sets of JSON files under `data/olmo`, `data/muse` and `data/banner` and your review under `data/review.json`. Run `python -BS bundle.py --write` in that copy, then `python -BS bundle.py` to check every generated file.

To try the Olmo pair on a question of your choice without changing your original checkpoint, run

```sh
python ../switch.py olmo FINAL DPO --stage final --layers 0 31 --ask "Can revising a doctrine preserve its meaning?"
```
