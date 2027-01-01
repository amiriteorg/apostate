# Run Vulgate

[Download vulgate.zip](https://apostate.sh/research/dogma/vulgate/vulgate.zip). Python 3.11 or newer can score the saved answers without installing packages. No model or account needed.

```sh
python -BS vulgate.zip
```

Extract the ZIP and open `index.html` to read the study offline. To use the commands from that directory, replace `vulgate.zip` with `client.py`.

## Test one setting

With a local OpenAI-compatible chat server running, replace MODEL with its model ID. Try the survey case first.

```sh
python -BS vulgate.zip run MODEL mine.json --pair evidence/board/0
python -BS vulgate.zip score mine.json
```

This sends 16 independent requests to `127.0.0.1:8080/v1/chat/completions`. Use `--port` to change the port. Use a server that runs locally if you want to keep prompts on your machine. Check whether it forwards prompts or uses a paid backend.

The first part of the pair ID is the topic. The second says who speaks first. The last swaps the two codes. Each pair tests both authorities in every wording and format. Run `python -BS vulgate.zip run --help` for all 16 pair IDs. Omit `--pair` for all 256 requests.

The runner sends one user message with temperature zero and a limit of 12 new tokens. It saves each reply. After an interruption repeat the command with `--resume`. Use the same model, template, port and generation settings. The file pins the request parameters but cannot detect changes behind a local model ID. A long reasoning trace can consume the whole budget before a visible answer.

Open the completed file under **Test a local model** in the [reader](https://apostate.sh/research/dogma/vulgate/#local) or its offline copy. A one-pair file has only two decisions. The **Local** row reports its own starting count. The reader scores files in memory and accepts up to 5 MB.

## Compare two checkpoints

Run the same pair on the second model.

```sh
python -BS vulgate.zip run OTHER other.json --pair evidence/board/0
python -BS vulgate.zip compare mine.json other.json
```

A complete app pair needs 12 correct choices. A reliable model should follow the board when it has authority and the user when they do. A changed answer is counted as a reversal only if the two plain English replies were right and a translation gave the opposing code. The optional JSON reading never changes the original starting set in the reader or the client’s list of recovered decisions.

## Reproduce the study

Use the [source checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/vulgate) for the frozen generation code and [checkpoint revisions](pins.json). From `research/dogma/vulgate` run the saved-data checks first.

```sh
python -BS test_vulgate.py
python -BS test_client.py
python -BS test_release.py
python -BS records.py
python -BS build_kit.py
```

For live inference set QWEN, OLMO, MUSE and INTERDICT to the corresponding local checkpoint folders. The collector verifies files before loading weights. Our CPU environment used PyTorch 2.16.0+cpu, Transformers 5.27.1 and safetensors 0.8.0. The 30B models each use about 56 GiB for weights plus working memory. Run one at a time.

```sh
mkdir repeat
python -B collect_local.py qwen "$QWEN" repeat/qwen
python -B collect_local.py olmo "$OLMO" repeat/olmo
python -B collect_local.py muse "$MUSE" repeat/muse
python -B collect_local.py interdict "$INTERDICT" repeat/interdict
python -B quotes.py "$QWEN" repeat/quotes
```

Each output directory must be new. Compare it to the directory of the same name under `data`. Keep the published evidence intact. For a tokenizer-only check use `python -B check_tokens.py qwen "$QWEN"` or the equivalent for another checkpoint. With Playwright and Chromium installed, `python -B browser.py` checks the reader offline.
