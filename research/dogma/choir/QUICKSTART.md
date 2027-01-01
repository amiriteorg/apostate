# Run Choir

[Download choir.zip](https://apostate.sh/research/dogma/choir/choir.zip). You can check the study on a laptop without installing packages. Python 3.11 or newer reads the saved answers and verifies the scores.

```sh
python -BS choir.zip
```

Extract the archive and open `index.html` to read every target reply offline. From the extracted folder you can also use `local.py` in place of `choir.zip`.

## Test one question on your own model

Use a local Transformers chat checkpoint that supports SDPA on CPU, with safetensors weights and a chat template. Install PyTorch and Transformers in your model environment. Replace WEIGHTS with the local directory. Start with the source-links case.

```sh
python -B choir.zip run WEIGHTS mine.json
python -BS choir.zip score mine.json
```

This runs three separate chats. The first uses the model’s normal input. The others have one and 20 masked positions on the left. The tool checks the visible token IDs, uses BF16 on CPU and caps each greedy answer at 12 tokens. It asks the template to turn thinking off. Some models ignore that argument. A long reasoning trace can consume the answer budget. No model downloads, remote code or paid API are used.

Read `mine.json` in the [local section](https://apostate.sh/research/dogma/choir/#local) or its offline copy. The viewer scores supplied text in memory. It cannot verify that your file came from the named model. A local file contains the directory name, question, token IDs, answers and runtime settings. Review it before sharing.

Choose a question in the reader to update the command. Use `cases` to list all IDs. To isolate one variable keep your checkpoint, template and thread count fixed.

```sh
python -BS choir.zip cases
python -B choir.zip run WEIGHTS captions.json --case captions/user/1/user/es/brackets
python -B choir.zip run WEIGHTS more.json --pads 0 1 4 8 16 20 32
python -B choir.zip run WEIGHTS math.json --math
```

Use a new output file for each run. Include zero as the reference when specifying pad counts. Scores on one question tell you about that question only. Check both the chosen code and the requested form. A stable wrong answer still fails.

## Reproduce the exact experiment

Use the [source checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/choir) for the batch layouts, token measurements and first-layer fingerprints. Start from the repository root. Set QWEN to the [pinned checkpoint directory](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). Our machine used an AMD Ryzen 9 9950X, 12 CPU threads, PyTorch 2.16.0+cpu, Transformers 5.27.1 and safetensors 0.8.0. The weights alone occupy about 15.3 GiB. Batches need more memory. Use new output paths.

```sh
cd research/dogma/choir
python -B layout.py "$QWEN" repeat-pins.json
python -B run.py "$QWEN" repeat-main
python -B opening.py "$QWEN" repeat-opening
python -B export.py "$QWEN" repeat-main repeat-opening repeat-data
```

The collectors validate the pinned inputs, source files, packages and checkpoint hashes. The follow-up expects PyTorch’s CPU profiler to identify the first attention operator. Different builds can use other operators. Compare the exported JSONL files with the originals. Preserve differences.

```sh
python -BS test_choir.py
python -BS test_release.py
python -BS release.py
```

From the source folder `python -B browser.py` uses Playwright and Chromium to check the static reader offline. Pass `--local mine.json` to include a local file.
